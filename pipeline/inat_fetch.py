#!/usr/bin/env python3
"""步骤 2 的取数：按学名从 iNaturalist 开放 API 拉可登记许可证的照片。

设计要点（都是踩过坑之后写死的）：

1. **只留能登记的照片**：`photo_license=cc0,cc-by,cc-by-nc`，且逐张把 license /
   license_url / 观察页 URL 写进 manifest —— 硬约束 6 要求「逐张登记来源与许可证」。
2. **可断点续跑**：按 `<obsId>_<photoId>.jpg` 命名，已存在就跳过，重跑不重复下载。
3. **按观察者记录**：manifest 里存 user_login，划分阶段靠它做「拍摄者隔离」。
4. **取 medium 而不是 large**：模型输入 256×256，1024 的源图对精度没有增益，
   单张却要 700 KB；本机实测 large 3–11 s 一张，medium 约 190 KB。
   手册要求的是「长边 ≤1024」，medium 同样满足。

用法：
  python pipeline/inat_fetch.py --what classes --per-class 300
  python pipeline/inat_fetch.py --what classes --per-class 300 --only 07,08,09
  python pipeline/inat_fetch.py --what other  --per-target 60
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.inaturalist.org/v1/observations"
UA = "PlantLens-coursework/0.1 (student project)"
ALLOWED = {"cc0", "cc-by", "cc-by-nc"}
ROOT = Path(__file__).resolve().parent.parent          # D:\dsh-test\work\plantlens
RAW = ROOT / "data" / "raw" / "inat"

# 负类候选：只保留「非目标植物」（按用户要求去掉猫），并扩充物种数以便做更难的分界
OTHER_TAXA = [
    ("other-tomato", "番茄", "Solanum lycopersicum"),
    ("other-maize", "玉米", "Zea mays"),
    ("other-lavender", "薰衣草", "Lavandula angustifolia"),
    ("other-pepper", "辣椒", "Capsicum annuum"),
    ("other-oak", "橡树", "Quercus robur"),
    ("other-maple", "挪威槭", "Acer platanoides"),
    ("other-pine", "欧洲赤松", "Pinus sylvestris"),
    ("other-fern", "蕨", "Polystichum munitum"),
    ("other-moss", "苔藓", "Bryum argenteum"),
    ("other-grass", "狗尾草", "Setaria viridis"),
    ("other-mint", "薄荷", "Mentha spicata"),
    ("other-gardenia", "栀子", "Gardenia jasminoides"),
    ("other-pothos", "绿萝", "Epipremnum aureum"),
    ("other-palm", "棕榈", "Trachycarpus fortunei"),
    ("other-cactus", "仙人掌", "Opuntia ficus-indica"),
]
def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "unknown"


def get_json(url: str, retries: int = 4) -> dict:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"GET 失败 {url}: {last}")


def photo_medium(url: str) -> str:
    """square/thumb/small → medium（长边约 500 px，见文件头说明）。"""
    return re.sub(r"/(square|thumb|small)\.(jpg|jpeg|png)$", r"/medium.\2", url, flags=re.I)


def download(url: str, dest: Path, retries: int = 3) -> int:
    """下载单张，返回字节数；失败抛异常。"""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 2048:
                raise RuntimeError(f"文件太小（{len(data)} B），疑似占位图")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return len(data)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def iter_observations(sci: str, want: int, log):
    """按页产出 (observation, photos)，直到攒够 want 张可用照片或翻完。"""
    per_page = 200
    page = 1
    got = 0
    while got < want and page <= 25:
        params = {
            "taxon_name": sci,
            "quality_grade": "research",
            "photos": "true",
            "photo_license": "cc0,cc-by,cc-by-nc",
            "per_page": per_page,
            "page": page,
            "order_by": "id",
            "order": "asc",
        }
        url = f"{API}?{urllib.parse.urlencode(params)}"
        payload = get_json(url)
        results = payload.get("results") or []
        if not results:
            log(f"    [信息] {sci} 第 {page} 页为空，共取到 {got} 张")
            return
        for obs in results:
            photos = [p for p in (obs.get("photos") or [])
                      if (p.get("license_code") or "").lower() in ALLOWED]
            if not photos:
                continue
            yield obs, photos
            got += len(photos)
            if got >= want:
                return
        page += 1
        time.sleep(1.0)


def fetch_target(target_id: str, zh: str, sci: str, want: int, manifest_path: Path, log) -> dict:
    """拉一个类目的照片，追加写 manifest，返回统计。"""
    outdir = RAW / target_id
    outdir.mkdir(parents=True, exist_ok=True)
    stats = {"id": target_id, "zh": zh, "sci": sci, "downloaded": 0, "skipped_existing": 0,
             "failed": 0, "observers": set(), "bytes": 0, "skipped_over_budget": 0}
    seen_obs: set = set()

    def record(obs, photo, path: Path, nbytes: int):
        entry = {
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "class_id": target_id,
            "zh": zh,
            "sci": sci,
            "obs_id": obs.get("id"),
            "photo_id": photo.get("id"),
            "observer": (obs.get("user") or {}).get("login"),
            "observed_on": obs.get("observed_on"),
            "place_guess": (obs.get("place_guess") or "")[:120],
            "license": photo.get("license_code"),
            "license_url": (f"https://creativecommons.org/licenses/{(photo.get('license_code') or 'cc0').lower().replace('-', '/')}/4.0/"),
            "photo_page": f"https://www.inaturalist.org/photos/{photo.get('id')}",
            "obs_page": f"https://www.inaturalist.org/observations/{obs.get('id')}",
            "source": "iNaturalist",
            "bytes": nbytes,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # 队列只铺 1.2 倍目标，多出来的不下载
    budget = int(want * 1.2) + 5
    jobs = []
    for obs, photos in iter_observations(sci, want, log):
        for photo in photos:
            if len(jobs) >= budget:
                break
            jobs.append((obs, photo, outdir / f"{obs.get('id')}_{photo.get('id')}.jpg"))
        if len(jobs) >= budget:
            break

    lock = threading.Lock()

    def work(job):
        obs, photo, dest = job
        if dest.exists() and dest.stat().st_size > 2048:
            with lock:
                stats["skipped_existing"] += 1
            return
        with lock:
            if stats["downloaded"] >= want:
                stats["skipped_over_budget"] += 1
                return
        try:
            n = download(photo_medium(photo.get("url") or ""), dest)
        except Exception as exc:  # noqa: BLE001
            with lock:
                stats["failed"] += 1
            log(f"    [失败] {exc}")
            return
        with lock:
            stats["downloaded"] += 1
            stats["bytes"] += n
            stats["observers"].add((obs.get("user") or {}).get("login"))
            seen_obs.add(obs.get("id"))
            record(obs, photo, dest, n)
        time.sleep(0.05)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(work, jobs))

    stats["observers"] = len(stats["observers"])
    stats["observations"] = len(seen_obs)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="从 iNaturalist 拉取开放许可照片并登记许可证")
    ap.add_argument("--what", choices=["classes", "other", "all"], default="all")
    ap.add_argument("--classes", default=str(ROOT / "api" / "classes.json"))
    ap.add_argument("--per-class", type=int, default=300, help="每类目标张数（含划分余量）")
    ap.add_argument("--per-target", type=int, default=60, help="每个负类目标张数")
    ap.add_argument("--only", default="", help="只跑逗号分隔的 class_id（06 / 06-trifolium_repens 都行）或负类目标 id")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    manifest = RAW / "manifest.jsonl"
    log_path = ROOT / "logs" / f"fetch_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    summary = []

    if args.what in ("classes", "all"):
        spec = json.loads(Path(args.classes).read_text(encoding="utf-8"))
        for cls in spec["classes"]:
            if cls["sci"] == "__other__":
                continue
            tid = f'{cls["id"]:02d}-{slugify(cls["sci"])}'
            keys = {tid, f'{cls["id"]:02d}', str(cls["id"])}
            if only and not (keys & only):
                continue
            log(f"[取数] {cls['zh']} ({cls['sci']}) -> 目标 {args.per_class} 张")
            try:
                summary.append(fetch_target(tid, cls["zh"], cls["sci"], args.per_class, manifest, log))
            except Exception as exc:  # noqa: BLE001
                log(f"  [中断] {cls['zh']}: {type(exc).__name__}: {exc}")
                summary.append({"id": tid, "zh": cls["zh"], "error": str(exc)})

    if args.what in ("other", "all"):
        for tid, zh, sci in OTHER_TAXA:
            if only and tid not in only:
                continue
            log(f"[负类] {zh} ({sci}) -> 目标 {args.per_target} 张")
            try:
                summary.append(fetch_target(tid, zh, sci, args.per_target, manifest, log))
            except Exception as exc:  # noqa: BLE001
                log(f"  [中断] {zh}: {type(exc).__name__}: {exc}")

    log("\n=== 汇总 ===")
    total_ok = 0
    for s in summary:
        log(f"  {s.get('id'):<26} 新下 {s.get('downloaded', 0):>4}  已存在 {s.get('skipped_existing', 0):>4}  "
            f"失败 {s.get('failed', 0):>3}  观察者 {s.get('observers', '-')}")
        total_ok += s.get("downloaded", 0)
    log(f"  合计新增 {total_ok} 张；manifest: {manifest}；日志: {log_path}")
    log_fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
