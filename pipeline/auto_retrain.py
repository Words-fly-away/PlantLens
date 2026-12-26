#!/usr/bin/env python3
"""PlantLens 自动刷新、扩类、重训和发布编排器。

默认只做候选采集和训练验证。传入 ``--refresh-all`` 会为已有植物类别抓取新观察图片。
传入 ``--promote`` 且质量门槛通过时，才会把
模型、类别表和前端模型原子替换到线上目录。候选物种来自命令行、watch 文件，
以及 api/data/autolearn_species.json 中已经由自动学习引擎发现的物种。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from .class_registry import append_plant_class, atomic_write_json, load_registry
    from .promote_bundle import promote
    from .split import build_splits
except ImportError:  # 直接执行 python pipeline/auto_retrain.py
    from class_registry import append_plant_class, atomic_write_json, load_registry
    from promote_bundle import promote
    from split import build_splits

ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "api"
NON_PLANT_FEEDBACK_LABELS = {"猫", "狗", "人", "汽车", "椅子", "手机截图", "截图", "非目标植物", "未知", "其他"}


def _load_json_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(x.get("zh", x) if isinstance(x, dict) else x).strip() for x in payload]
    return []


def _load_approved_feedback_names() -> list[str]:
    """从管理员已通过的纠错记录发现新物种候选，避免把普通用户文本直接当标签。"""
    db_path = API_DIR / "data" / "plantlens.db"
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT suggested_label FROM feedbacks "
                "WHERE status = 'approved' AND suggested_label IS NOT NULL AND trim(suggested_label) <> ''"
            ).fetchall()
        return [str(row[0]).strip() for row in rows
                if str(row[0]).strip() and str(row[0]).strip() not in NON_PLANT_FEEDBACK_LABELS]
    except sqlite3.Error:
        return []


def candidate_names(args) -> list[str]:
    names: list[str] = []
    names.extend([x.strip() for x in args.species.split(",") if x.strip()])
    watch_path = Path(args.watch_file)
    if not watch_path.is_absolute():
        watch_path = ROOT / watch_path
    names.extend(_load_json_list(watch_path))
    names.extend(_load_json_list(API_DIR / "data" / "autolearn_species.json"))
    names.extend(_load_approved_feedback_names())
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _base_entries(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"缺少基础数据 manifest：{path}。先运行数据清洗和划分流程。")
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        raise ValueError(f"基础 manifest 为空：{path}")
    return entries


def _quality_gate(
    metrics: dict,
    new_ids: list[int],
    min_overall: float,
    min_new_recall: float,
    baseline: dict | None = None,
    max_old_recall_drop: float = 0.05,
) -> tuple[bool, list[str]]:
    problems: list[str] = []
    best = metrics.get("best", {})
    if float(best.get("test_top1", 0.0)) < min_overall:
        problems.append(f"测试集 Top-1 {best.get('test_top1', 0):.3f} < {min_overall:.3f}")
    per_class = metrics.get("per_class", {})
    for cid in new_ids:
        rec = float(per_class.get(str(cid), {}).get("recall", 0.0))
        if rec < min_new_recall:
            problems.append(f"新类别 {cid} recall {rec:.3f} < {min_new_recall:.3f}")
    if baseline:
        old_per_class = baseline.get("per_class", {})
        for key, old in old_per_class.items():
            if int(key) in new_ids:
                continue
            old_recall = float(old.get("recall", 0.0))
            new_recall = float(per_class.get(key, {}).get("recall", 0.0))
            if old_recall - new_recall > max_old_recall_drop:
                problems.append(f"旧类别 {key} recall 下降 {old_recall - new_recall:.3f} > {max_old_recall_drop:.3f}")
    return not problems, problems


def _notify_running_api() -> dict | None:
    """发布后通知正在运行的 API 热加载。未配置时由 systemd/容器重启负责加载。"""
    url = os.environ.get("PLANTLENS_RELOAD_URL", "").strip()
    token = os.environ.get("PLANTLENS_RELOAD_TOKEN", "").strip()
    if not url or not token:
        return None
    req = urllib.request.Request(url, method="POST", headers={"X-PlantLens-Reload-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"模型文件已发布，但 API 热加载失败：{exc}") from exc


def main() -> int:
    ap = argparse.ArgumentParser(description="从 Pl@ntNet/GBIF 自动扩展 PlantLens 类别并重训")
    ap.add_argument("--species", default="", help="逗号分隔的植物名，可选")
    ap.add_argument("--watch-file", default="data/autoretrain_watch.json")
    ap.add_argument("--samples-per-class", type=int, default=60)
    ap.add_argument("--min-samples", type=int, default=40)
    ap.add_argument("--min-refresh-samples", type=int, default=5,
                    help="刷新已有类别时每类至少需要的新照片数")
    ap.add_argument("--train-per-class", type=int, default=30)
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-overall-top1", type=float, default=0.70)
    ap.add_argument("--min-new-recall", type=float, default=0.70)
    ap.add_argument("--max-old-recall-drop", type=float, default=0.05)
    ap.add_argument("--refresh-all", action="store_true",
                    help="每天为所有已注册植物抓取新照片，同时处理管理员审核通过的新物种")
    args = ap.parse_args()

    classes_path = API_DIR / "classes.json"
    registry = load_registry(classes_path)
    existing = {str(c["zh"]).strip().lower() for c in registry["classes"]}
    existing |= {str(c["sci"]).strip().lower() for c in registry["classes"]}
    discovered_names = candidate_names(args)
    if args.refresh_all:
        known_plant_names = [c["zh"] for c in registry["classes"]
                             if not str(c.get("sci", "")).startswith("__")]
        names = known_plant_names + discovered_names
    else:
        names = [n for n in discovered_names if n.strip().lower() not in existing]
    if not names:
        print("没有发现需要处理的候选植物。可用 --species、--refresh-all 或管理员审核触发自动学习。")
        return 0
    if args.dry_run:
        print(json.dumps({"candidates": names, "current_classes": len(registry["classes"]),
                          "refresh_all": args.refresh_all}, ensure_ascii=False, indent=2))
        return 0

    base_manifest = ROOT / "data" / "clean" / "manifest.jsonl"
    base_entries = _base_entries(base_manifest)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stage = ROOT / "artifacts" / "retrain" / stamp
    sample_root = ROOT / "data" / "autoretrain" / "images"
    stage.mkdir(parents=True, exist_ok=True)
    sample_root.mkdir(parents=True, exist_ok=True)

    # 延迟导入 API 模块，避免 --dry-run 也要求 ONNX Runtime 已安装。
    sys.path.insert(0, str(API_DIR))
    from autolearn import crawl_plantnet_images, fetch_plant_info

    all_entries = list(base_entries)
    known_occ_ids = {str(e.get("obs_id")) for e in base_entries if e.get("obs_id") is not None}
    proposed = registry
    new_ids: list[int] = []
    discovered: list[dict] = []
    seen_species: set[str] = set()
    new_images_total = 0
    for name in names:
        info = fetch_plant_info(name, {c["id"]: c for c in proposed["classes"]})
        species_key = info["sci"].strip().lower()
        if species_key in seen_species:
            continue
        seen_species.add(species_key)
        existing_entry = next((c for c in proposed["classes"]
                               if c["zh"] == info["zh"] or c["sci"].lower() == species_key), None)
        is_new = existing_entry is None
        if is_new:
            proposed = append_plant_class(proposed, info)
            cid = proposed["classes"][-1]["id"]
            new_ids.append(cid)
        else:
            cid = existing_entry["id"]
        slug = urllib.parse.quote(info["zh"], safe="")
        save_dir = sample_root / f"{cid:03d}_{slug}"
        images = crawl_plantnet_images(
            info["sci"], info["zh"], save_dir, limit=args.samples_per_class,
            exclude_occ_ids=known_occ_ids,
        )
        unique_images = []
        seen_hashes: set[str] = set()
        for item in images:
            digest = hashlib.sha256(Path(item["local_path"]).read_bytes()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            unique_images.append(item)
        images = unique_images
        if not images:
            discovered.append({"info": info, "class_id": cid, "samples": 0,
                               "status": "no_new_samples", "new_class": is_new})
            continue
        min_required = args.min_samples if is_new else args.min_refresh_samples
        if len(images) < min_required:
            if is_new:
                raise RuntimeError(f"{info['zh']} 只采集到 {len(images)} 张，低于门槛 {min_required}，不会扩类")
            discovered.append({"info": info, "class_id": cid, "samples": len(images),
                               "status": "below_refresh_threshold", "new_class": False})
            continue
        observers = {str(item.get("observer") or item.get("occ_id")) for item in images}
        if len(observers) < 3:
            if is_new:
                raise RuntimeError(f"{info['zh']} 的独立观察来源少于 3 个，不会扩类")
            discovered.append({"info": info, "class_id": cid, "samples": len(images),
                               "status": "below_observer_threshold", "new_class": False})
            continue
        for item in images:
            all_entries.append({
                "file": str(Path(item["local_path"]).relative_to(ROOT)).replace("\\", "/"),
                "class_id": str(cid), "zh": info["zh"], "sci": info["sci"],
                "observer": item.get("observer") or item.get("occ_id"),
                "license": item.get("license", "unknown"), "obs_id": item.get("occ_id"),
                "source": "Pl@ntNet/GBIF", "url": item.get("image_url"),
            })
        known_occ_ids.update(str(item.get("occ_id")) for item in images if item.get("occ_id") is not None)
        new_images_total += len(images)
        discovered.append({"info": info, "class_id": cid, "samples": len(images),
                           "observers": len(observers), "status": "collected", "new_class": is_new})

    if new_images_total == 0:
        print("没有抓到新的 Pl@ntNet 图片，本轮不启动训练。")
        return 0

    manifest = stage / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in all_entries) + "\n", encoding="utf-8")
    rows, report = build_splits(all_entries, args.train_per_class, args.val_per_class, args.test_per_class, seed=42)
    split_dir = stage / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    import csv

    for split_name, split_rows in rows.items():
        with (split_dir / f"{split_name}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["path", "label", "class_zh", "sci", "observer", "license", "obs_id", "source"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(split_rows)
    (stage / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    atomic_write_json(stage / "classes.json", proposed)
    (stage / "discovered.json").write_text(json.dumps(discovered, ensure_ascii=False, indent=2), encoding="utf-8")

    train_cmd = [sys.executable, str(ROOT / "pipeline" / "train_efficientnet.py"), "--root", str(ROOT),
                 "--classes", str(stage / "classes.json"), "--splits", str(split_dir), "--out", str(stage),
                 "--device", args.device]
    active_checkpoint = ROOT / "artifacts" / "active_checkpoint.pt"
    if active_checkpoint.exists():
        train_cmd.extend(["--checkpoint", str(active_checkpoint)])
    print("开始训练：", " ".join(train_cmd))
    subprocess.run(train_cmd, check=True)
    metrics = json.loads((stage / "metrics.json").read_text(encoding="utf-8"))
    baseline = None
    active_release = ROOT / "artifacts" / "active_release.json"
    if active_release.exists():
        try:
            baseline = json.loads(active_release.read_text(encoding="utf-8")).get("metrics")
        except Exception:
            baseline = None
    ok, problems = _quality_gate(metrics, new_ids, args.min_overall_top1, args.min_new_recall,
                                 baseline=baseline, max_old_recall_drop=args.max_old_recall_drop)
    (stage / "quality_gate.json").write_text(json.dumps({"ok": ok, "problems": problems}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not ok:
        raise RuntimeError("质量门槛未通过：" + "；".join(problems))
    if args.promote:
        print(json.dumps({"promotion": promote(stage, ROOT), "reload": _notify_running_api()}, ensure_ascii=False, indent=2))
    else:
        print(f"验证通过，产物保存在 {stage}。需要发布时追加 --promote。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
