"""PlantLens 自动学习引擎（Auto-Learn Engine）。

完整闭环：
  1. 联网爬取植物百科信息（中文维基百科 REST/MediaWiki API + GBIF 物种分类库校验学名与科属）
  2. 在 Pl@ntNet 平台（GBIF 官方 Pl@ntNet Observations 数据集）自动采集对应物种野外观测原图
  3. 自动去 EXIF、提取视觉+语义融合特征、执行 80/20 留出集自测验证，并写入已审核视觉记忆库（即时生效）
  4. 自动归档为增量训练样本，可一键导出 ZIP 送入 Colab GPU 微调 EfficientNet-B0 权重
"""
from __future__ import annotations

import json
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi
import numpy as np

from memory import extract_embedding, strip_exif_jpeg
from preprocess import preprocess

PLANTNET_DATASET_KEY = "7a3679ef-5582-4aaa-81f0-8c2545cafc81"
SSL_CTX = ssl.create_default_context(cafile=certifi.where())
UA = "Mozilla/5.0 (PlantLens-AutoLearn/2.6; +https://github.com/Words-fly-away/PlantLens)"

# 常见中文植物名 -> 拉丁学名快速映射（作为维基百科/GBIF 解析的加速与兜底）
COMMON_ZH_TO_SCI: dict[str, str] = {
    "梅花": "Prunus mume",
    "梅": "Prunus mume",
    "牡丹": "Paeonia suffruticosa",
    "芍药": "Paeonia lactiflora",
    "桃花": "Prunus persica",
    "玫瑰": "Rosa rugosa",
    "菊花": "Chrysanthemum morifolium",
    "兰花": "Cymbidium goeringii",
    "水仙": "Narcissus tazetta",
    "茉莉": "Jasminum sambac",
    "茉莉花": "Jasminum sambac",
    "栀子花": "Gardenia jasminoides",
    "海棠": "Malus spectabilis",
    "迎春花": "Jasminum nudiflorum",
    "连翘": "Forsythia suspensa",
    "玉兰": "Magnolia denudata",
    "白玉兰": "Magnolia denudata",
    "紫薇": "Lagerstroemia indica",
    "合欢": "Albizia julibrissin",
    "夹竹桃": "Nerium oleander",
    "含羞草": "Mimosa pudica",
    "仙人掌": "Opuntia ficus-indica",
    "芦荟": "Aloe vera",
    "绿萝": "Epipremnum aureum",
    "吊兰": "Chlorophytum comosum",
    "虎尾兰": "Dracaena trifasciata",
    "发财树": "Pachira aquatica",
    "龟背竹": "Monstera deliciosa",
    "君子兰": "Clivia miniata",
    "风信子": "Hyacinthus orientalis",
    "百合": "Lilium brownii",
    "康乃馨": "Dianthus caryophyllus",
    "虞美人": "Papaver rhoeas",
    "格桑花": "Cosmos bipinnatus",
    "波斯菊": "Cosmos bipinnatus",
    "油菜花": "Brassica napus",
    "梨花": "Pyrus pyrifolia",
    "杏花": "Prunus armeniaca",
    "石榴": "Punica granatum",
    "柿树": "Diospyros kaki",
    "枫树": "Acer rubrum",
    "梧桐": "Firmiana simplex",
    "法桐": "Platanus × acerifolia",
    "柳树": "Salix babylonica",
    "松树": "Pinus sylvestris",
    "竹子": "Phyllostachys edulis",
}

BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+(?:×\s+)?[a-z]{2,})\b")


def _http_get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str, timeout: int = 18) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
        return resp.read()


def _extract_binomial_from_text(text: str) -> str | None:
    for m in BINOMIAL_RE.finditer(text or ""):
        cand = m.group(1).strip()
        # Filter out non-botanical English phrases
        if cand.split()[0] in {"The", "This", "That", "In", "On", "For", "With", "From", "China", "Asia", "Europe"}:
            continue
        return cand
    return None


def fetch_plant_info(query: str, existing_classes: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """联网爬取植物百科信息（中文维基百科 + GBIF 物种库校验）。"""
    q = query.strip()
    if not q:
        raise ValueError("植物名称不能为空")

    sci_guess = None
    zh_name = q
    # 1. 若已在 20 类里，直接参考其学名
    if existing_classes:
        for c in existing_classes.values():
            if c.get("zh") == q or str(c.get("sci", "")).lower() == q.lower():
                zh_name = c.get("zh") or q
                sci_guess = c.get("sci")
                break

    if not sci_guess and q in COMMON_ZH_TO_SCI:
        sci_guess = COMMON_ZH_TO_SCI[q]
    elif not sci_guess and BINOMIAL_RE.fullmatch(q):
        sci_guess = q

    wiki_extract = ""
    wiki_title = zh_name
    wiki_url = ""
    wiki_desc = ""

    # 2. 爬取中文维基百科 REST Summary
    try:
        w = _http_get_json(
            f"https://zh.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(zh_name)}",
            timeout=12,
        )
        wiki_title = w.get("title") or zh_name
        wiki_extract = (w.get("extract") or "").strip()
        wiki_desc = (w.get("description") or "").strip()
        wiki_url = (w.get("content_urls", {}).get("desktop", {}).get("page") or "")
        if not sci_guess:
            sci_guess = _extract_binomial_from_text(wiki_extract) or _extract_binomial_from_text(wiki_desc)
    except Exception:
        pass

    # 3. 若摘要里没有拉丁学名，通过 MediaWiki API 查英文跨语言标题或页面首段源码
    if not sci_guess:
        try:
            mw_url = (
                "https://zh.wikipedia.org/w/api.php?"
                + urllib.parse.urlencode({
                    "action": "query",
                    "titles": wiki_title,
                    "prop": "langlinks|revisions",
                    "lllang": "en",
                    "rvprop": "content",
                    "rvsection": "0",
                    "format": "json",
                })
            )
            mw = _http_get_json(mw_url, timeout=12)
            pages = mw.get("query", {}).get("pages", {})
            for page in pages.values():
                revs = page.get("revisions") or []
                if revs:
                    wikitext = revs[0].get("*", "")
                    m_bi = re.search(r"binomial\s*=\s*'*([A-Z][a-z]+\s+(?:×\s+)?[a-z]+)", wikitext)
                    if m_bi:
                        sci_guess = m_bi.group(1).strip()
                if not sci_guess:
                    lls = page.get("langlinks") or []
                    if lls:
                        en_title = lls[0].get("*", "")
                        if en_title:
                            en_w = _http_get_json(
                                f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(en_title)}",
                                timeout=12,
                            )
                            sci_guess = _extract_binomial_from_text(en_w.get("extract", "")) or en_title
        except Exception:
            pass

    # 4. 用 GBIF Species Match / Search 校验规范学名与科属
    family_name = ""
    genus_name = ""
    canonical_sci = sci_guess or q
    if sci_guess:
        try:
            gm = _http_get_json(
                "https://api.gbif.org/v1/species/match?"
                + urllib.parse.urlencode({"name": sci_guess, "kingdom": "Plantae"}),
                timeout=12,
            )
            if gm.get("matchType") != "NONE":
                canonical_sci = gm.get("canonicalName") or gm.get("species") or sci_guess
                family_name = gm.get("family") or ""
                genus_name = gm.get("genus") or ""
        except Exception:
            pass

    # 若仍未解析出学名，尝试 GBIF 全文搜索
    if not family_name:
        try:
            gs = _http_get_json(
                "https://api.gbif.org/v1/species/search?"
                + urllib.parse.urlencode({"q": canonical_sci, "rank": "SPECIES", "limit": 1}),
                timeout=12,
            )
            res = gs.get("results") or []
            if res:
                canonical_sci = res[0].get("canonicalName") or canonical_sci
                family_name = res[0].get("family") or ""
                genus_name = res[0].get("genus") or ""
        except Exception:
            pass

    family_display = " · ".join([x for x in (family_name, genus_name) if x]) or (wiki_desc or "植物界（自动爬取）")
    features = wiki_extract[:220] + ("…" if len(wiki_extract) > 220 else "") if wiki_extract else f"{zh_name}（学名：{canonical_sci}），由 PlantLens 自动学习引擎联网采集。"

    # 粗略从摘要中提取花期提示
    bloom_m = re.search(r"(花期[^。；，]{2,20}|[1-9一二三四五六七八九十冬春夏秋]+至[1-9一二三四五六七八九十]+月开花)", wiki_extract)
    bloom = bloom_m.group(1) if bloom_m else "详见百科特征（自动采集）"

    return {
        "zh": zh_name,
        "sci": canonical_sci,
        "family": family_display,
        "bloom": bloom,
        "features": features,
        "similar": "自动学习收录物种，建议结合花叶形态辨识",
        "habitat": "野外与园林常见（Pl@ntNet 联网样本）",
        "wiki_title": wiki_title,
        "source_url": wiki_url or f"https://www.gbif.org/species/search?q={urllib.parse.quote(canonical_sci)}",
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def crawl_plantnet_images(
    sci_name: str,
    zh_name: str,
    save_dir: Path,
    limit: int = 12,
    exclude_occ_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """从 Pl@ntNet 官方 GBIF 数据集并行采集真实植物观测图片并去 EXIF 保存。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    limit = max(3, min(int(limit), 300))

    queries = [sci_name]
    parts = sci_name.split()
    if len(parts) >= 2:
        queries.append(parts[0])  # 若种级样本不足，降级到同属补足

    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    excluded = {str(x) for x in (exclude_occ_ids or set())}
    for q in queries:
        if len(candidates) >= limit * 2:
            break
        qs = urllib.parse.urlencode({
            "datasetKey": PLANTNET_DATASET_KEY,
            "scientificName": q,
            "mediaType": "StillImage",
            "limit": min(300, limit * 4),
        })
        try:
            data = _http_get_json(f"https://api.gbif.org/v1/occurrence/search?{qs}", timeout=18)
        except Exception:
            continue
        for rec in data.get("results", []):
            occ_id = str(rec.get("key", ""))
            if occ_id in excluded:
                continue
            country = rec.get("countryCode") or ""
            for m in rec.get("media", []):
                if m.get("type") != "StillImage":
                    continue
                img_url = m.get("identifier", "")
                if not img_url or "plantnet.org" not in img_url or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                candidates.append({
                    "occ_id": occ_id,
                    "country": country,
                    "observer": rec.get("recordedBy") or rec.get("identifiedBy") or f"occ_{occ_id}",
                    "license": rec.get("license") or "unknown",
                    "image_url": img_url,
                    "query": q,
                })
                break

    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", zh_name).strip("_") or "plant"

    def _download_one(cand: dict[str, Any]) -> dict[str, Any] | None:
        dl_url = cand["image_url"].replace("/image/o/", "/image/m/")
        raw = None
        for u in (dl_url, cand["image_url"]):
            try:
                b = _http_get_bytes(u, timeout=16)
                if len(b) >= 3000:
                    raw = b
                    break
            except Exception:
                continue
        if not raw:
            return None
        try:
            clean = strip_exif_jpeg(raw, max_side=640)
        except Exception:
            return None
        fname = f"autolearn_{slug}_{cand['occ_id']}.jpg"
        fpath = save_dir / fname
        fpath.write_bytes(clean)
        return {
            **cand,
            "filename": fname,
            "rel_path": f"images/{fname}",
            "local_path": str(fpath),
            "bytes": len(clean),
        }

    saved: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_download_one, c) for c in candidates[: limit * 2]]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                saved.append(res)
                if len(saved) >= limit:
                    break
    return saved


class AutoLearnManager:
    """后台异步自动学习任务调度器（支持单物种与多物种批量排队学习）。"""

    def __init__(
        self,
        db: Any,
        predictor: Any,
        classes_dict: dict[int, dict[str, Any]],
        feedback_img_dir: Path,
        species_store_path: Path,
    ) -> None:
        self.db = db
        self.predictor = predictor
        self.classes_dict = classes_dict
        self.feedback_img_dir = feedback_img_dir
        self.species_store_path = species_store_path
        self.species_store_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def list_learned_species(self) -> list[dict[str, Any]]:
        if not self.species_store_path.exists():
            return []
        try:
            return json.loads(self.species_store_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save_learned_species(self, info: dict[str, Any], sample_count: int, val_metrics: dict[str, Any]) -> None:
        with self._lock:
            items = self.list_learned_species()
            items = [x for x in items if x.get("zh") != info.get("zh")]
            entry = {
                **info,
                "sample_count": sample_count,
                "val_metrics": val_metrics,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            items.insert(0, entry)
            self.species_store_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in sorted(self._jobs.values(), key=lambda x: x["created_at"], reverse=True)[:20]]

    def _log(self, job_id: str, msg: str, **updates: Any) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            j = self._jobs[job_id]
            j["logs"].append(f"[{ts}] {msg}")
            j.update(updates)

    def start_job(self, queries: list[str], samples_per_species: int, actor: str) -> dict[str, Any]:
        clean_queries = [q.strip() for q in queries if q.strip()]
        if not clean_queries:
            raise ValueError("请至少输入一个植物名称或学名")
        job_id = str(uuid.uuid4())[:12]
        job = {
            "id": job_id,
            "queries": clean_queries,
            "samples_per_species": max(3, min(int(samples_per_species), 30)),
            "actor": actor,
            "status": "running",
            "stage": "init",
            "progress": 5,
            "logs": [],
            "results": [],
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        t = threading.Thread(target=self._run_job, args=(job_id,), daemon=True)
        t.start()
        return dict(job)

    def _run_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        queries = job["queries"]
        n_samples = job["samples_per_species"]
        actor = job["actor"]
        total_q = len(queries)
        results: list[dict[str, Any]] = []

        try:
            for idx, q in enumerate(queries):
                base_p = int(idx / total_q * 90) + 5
                span = max(10, int(90 / total_q))

                self._log(job_id, f"🌐 ({idx+1}/{total_q}) 正在联网爬取「{q}」的植物百科与学名…", stage="crawling_info", progress=base_p)
                info = fetch_plant_info(q, self.classes_dict)
                self._log(
                    job_id,
                    f"✅ 已获取百科：{info['zh']}（学名：{info['sci']} · {info['family']}）",
                    progress=base_p + int(span * 0.25),
                )

                self._log(job_id, f"📸 正在从 Pl@ntNet 爬取「{info['sci']}」野外观测原图（目标 {n_samples} 张）…", stage="crawling_plantnet")
                imgs = crawl_plantnet_images(info["sci"], info["zh"], self.feedback_img_dir, limit=n_samples)
                if not imgs:
                    self._log(job_id, f"⚠️ Pl@ntNet 未检索到「{info['sci']}」的公开图片，跳过该物种。")
                    results.append({"query": q, "info": info, "status": "no_images", "samples": 0})
                    continue
                self._log(
                    job_id,
                    f"✅ 成功从 Pl@ntNet 采集并清洗 {len(imgs)} 张原图！",
                    progress=base_p + int(span * 0.6),
                )

                self._log(job_id, f"🧠 正在提取 EfficientNet-B0 语义与视觉融合特征并训练记忆原型…", stage="training")
                t0 = time.perf_counter()
                embeddings: list[list[float]] = []
                fb_ids: list[str] = []
                for im_meta in imgs:
                    raw = Path(im_meta["local_path"]).read_bytes()
                    probs = None
                    if self.predictor.ready:
                        try:
                            probs = self.predictor.predict(preprocess(raw))[0]
                        except Exception:
                            probs = None
                    emb = extract_embedding(raw, probs)
                    embeddings.append(emb)

                    note = f"🤖 自动学习采集自 Pl@ntNet ({info['sci']}, 国家:{im_meta['country'] or '-'}) | 原图: {im_meta['image_url']}"
                    fb = self.db.add_feedback(
                        image_id=im_meta["filename"],
                        suggested_label=info["zh"],
                        prediction_id=None,
                        note=note,
                        image_path=im_meta["rel_path"],
                    )
                    fid = fb["id"] if isinstance(fb, dict) else str(fb)
                    self.db.review_feedback(
                        fid,
                        decision="approved",
                        reviewer=f"{actor}(autolearn)",
                        comment=f"自动学习引擎入库（{info['sci']}）",
                        embedding=emb,
                    )
                    fb_ids.append(fid)

                # 80/20 留出集自测验证（计算类内余弦相似度与原型命中率）
                arr = np.asarray(embeddings, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                arr = arr / np.clip(norms, 1e-6, None)
                split = max(1, int(len(arr) * 0.8))
                train_mat = arr[:split]
                val_mat = arr[split:] if split < len(arr) else arr[-1:]
                centroid = train_mat.mean(axis=0)
                centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-6)
                # 留出集对训练集最大余弦相似度 + 对质心相似度
                val_max_sims = (val_mat @ train_mat.T).max(axis=1)
                val_cen_sims = val_mat @ centroid
                train_ms = round((time.perf_counter() - t0) * 1000, 1)
                val_metrics = {
                    "train_samples": int(len(train_mat)),
                    "val_samples": int(len(val_mat)),
                    "val_avg_nn_sim": round(float(val_max_sims.mean()), 4),
                    "val_centroid_sim": round(float(val_cen_sims.mean()), 4),
                    "train_ms": train_ms,
                }

                # 同步把类质心也写入一条原型记录（进一步提升跨视角召回率）
                cen_fb = self.db.add_feedback(
                    image_id=f"autolearn_centroid_{info['zh']}.proto",
                    suggested_label=info["zh"],
                    prediction_id=None,
                    note=f"🤖 自动学习类原型质心（融合 {len(imgs)} 张 Pl@ntNet 样本）",
                    image_path=imgs[0]["rel_path"],
                )
                cen_fid = cen_fb["id"] if isinstance(cen_fb, dict) else str(cen_fb)
                self.db.review_feedback(
                    cen_fid,
                    decision="approved",
                    reviewer=f"{actor}(autolearn-centroid)",
                    comment=f"自动学习原型质心（{info['sci']}）",
                    embedding=[round(float(v), 5) for v in centroid.tolist()],
                )

                self._save_learned_species(info, len(imgs), val_metrics)
                self.db.add_audit_log(
                    actor=actor,
                    action="autolearn_species",
                    target=f"{info['zh']} ({info['sci']})",
                    detail=f"Pl@ntNet采集{len(imgs)}张, 特征训练耗时{train_ms}ms, 验证质心相似度{val_metrics['val_centroid_sim']:.3f}",
                )
                self._log(
                    job_id,
                    f"🎉 「{info['zh']}」自动学习完成！入库 {len(imgs)} 张样本 + 1 个类原型质心（耗时 {train_ms} ms，验证质心相似度 {val_metrics['val_centroid_sim']*100:.1f}%），现已支持实时识别！",
                    progress=base_p + span,
                )
                results.append({
                    "query": q,
                    "status": "learned",
                    "info": info,
                    "samples": len(imgs),
                    "feedback_ids": fb_ids[:6],
                    "val_metrics": val_metrics,
                })

            self._log(
                job_id,
                f"🏁 全部自动学习任务结束（共处理 {len(results)} 个物种）。",
                status="done",
                stage="done",
                progress=100,
                results=results,
                finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        except Exception as exc:
            self._log(
                job_id,
                f"❌ 自动学习任务异常：{type(exc).__name__}: {exc}",
                status="failed",
                stage="failed",
                error=str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
