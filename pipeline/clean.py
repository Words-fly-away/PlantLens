#!/usr/bin/env python3
"""步骤 2 的清洗：格式统一 + 坏图剔除 + pHash 去重。

规则全部照 03 手册，不自由发挥：

| 手册条目 | 这里的实现 |
|---|---|
| 转 JPG、长边 ≤1024 | Pillow 重编码 quality=88，`ImageOps.exif_transpose` 先纠正方向 |
| 删元数据 | 重编码时不传 exif，Pillow 天然写不出原 EXIF（顺手满足隐私要求） |
| 糊图 | 灰度方差 < 20 → 剔除 |
| 纯色/截图 | 量化到 4 bit/通道后最大众数占比 > 95% → 剔除 |
| 宽高比异常 | > 4 或 < 0.25 → 剔除 |
| 去重 | pHash 64 位（32×32 灰度 → 二维 DCT → 8×8 取中位数），汉明距离 ≤6 视为重复，保留分辨率高的 |

输出：
  data/clean/<class_id>-<slug>/xxx.jpg
  data/clean/manifest.jsonl    # 每张一行：file/label/observer/license/url/phash/w/h
  logs/clean_report.json       # 每类：读入/通过/各原因剔除/去重，给证据文档直接用

用法：
  python pipeline/clean.py
  python pipeline/clean.py --limit 200      # 先小样本试跑
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "inat"
CLEAN = ROOT / "data" / "clean"
MIN_SIDE = 200          # 短边下限：再小就没法裁 256
MAX_SIDE = 1024
GRAY_VAR_MIN = 20.0
MONO_RATIO_MAX = 0.95
ASPECT_MAX = 4.0
ASPECT_MIN = 0.25
HAMMING_MAX = 6


# ---------------------------------------------------------------- pHash ---
def _dct_matrix(n: int) -> np.ndarray:
    """DCT-II 正交矩阵（不做 scipy 依赖）。"""
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    m[0, :] /= math.sqrt(2.0)
    return m


_DCT32 = _dct_matrix(32)


def phash(img: Image.Image) -> tuple[int, list[int]]:
    """返回 (64 位整数指纹, 比特列表)。比特列表用于向量化算汉明距离。"""
    g = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    d = _DCT32 @ a @ _DCT32.T
    block = d[:8, :8].flatten()
    med = np.median(block[1:])          # 丢掉直流分量再取中位数
    bits = [1 if v > med else 0 for v in block]
    value = 0
    for b in bits:
        value = (value << 1) | b
    return value, bits


def hamming_to_set(bits: list[int], matrix: np.ndarray) -> np.ndarray:
    """bits(64,) 与 matrix(N,64) 的汉明距离。"""
    b = np.asarray(bits, dtype=np.uint8)
    return (matrix != b).sum(axis=1)


# ------------------------------------------------------------- 单图检查 ---
def inspect(path: Path) -> tuple[Image.Image | None, str | None, dict]:
    """打开并检查一张图。返回 (图, 拒绝原因, 度量)。"""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            metrics = {"w": w, "h": h}
            if min(w, h) < MIN_SIDE:
                return None, "short_side_lt_200", metrics
            if h and (w / h > ASPECT_MAX or w / h < ASPECT_MIN):
                return None, "aspect_ratio", metrics
            im = im.convert("RGB")
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / max(w, h)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
            gray = np.asarray(im.convert("L"), dtype=np.float32)
            var = float(gray.var())
            metrics["gray_var"] = round(var, 2)
            if var < GRAY_VAR_MIN:
                return None, "blurry_gray_var_lt_20", metrics
            q = (np.asarray(im, dtype=np.uint8) >> 4).astype(np.int32)
            codes = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
            counts = np.bincount(codes.ravel(), minlength=4096)
            mono = float(counts.max() / codes.size)
            metrics["mono_ratio"] = round(mono, 4)
            if mono > MONO_RATIO_MAX:
                return None, "monochrome_gt_95pct", metrics
            return im, None, metrics
    except Exception as exc:  # noqa: BLE001 - 坏图就是坏图，不需要精确区分
        return None, f"decode_error:{type(exc).__name__}", {}


def main() -> int:
    ap = argparse.ArgumentParser(description="清洗与去重 iNaturalist 原始图")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(CLEAN))
    ap.add_argument("--limit", type=int, default=0, help="每类最多处理多少张（调试用）")
    ap.add_argument("--rebuild", action="store_true", help="清空 data/clean 重来")
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    if args.rebuild and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_src = raw_dir / "manifest.jsonl"
    if not manifest_src.exists():
        print(f"[错误] 找不到 {manifest_src}，先跑 inat_fetch.py")
        return 2
    entries = [json.loads(line) for line in manifest_src.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"读入 manifest {len(entries)} 条")

    by_class = defaultdict(list)
    for e in entries:
        by_class[e["class_id"]].append(e)

    report = {"started_at": datetime.now().isoformat(timespec="seconds"), "rules": {
        "min_side": MIN_SIDE, "max_side": MAX_SIDE, "gray_var_min": GRAY_VAR_MIN,
        "mono_ratio_max": MONO_RATIO_MAX, "aspect_range": [ASPECT_MIN, ASPECT_MAX],
        "hamming_max": HAMMING_MAX}, "classes": {}}

    kept_all: list[dict] = []
    for class_id in sorted(by_class):
        items = by_class[class_id]
        if args.limit:
            items = items[: args.limit]
        rejects = Counter()
        candidates = []
        for e in items:
            src = ROOT / e["file"]
            if not src.exists():
                rejects["file_missing"] += 1
                continue
            im, reason, metrics = inspect(src)
            if im is None:
                rejects[reason or "unknown"] += 1
                continue
            ph, bits = phash(im)
            candidates.append({**e, "_img": im, "phash": ph, "bits": bits, "metrics": metrics,
                               "pixels": metrics["w"] * metrics["h"]})

        # 去重：按分辨率从高到低，逐个与已保留的比汉明距离
        candidates.sort(key=lambda c: c["pixels"], reverse=True)
        kept: list[dict] = []
        if candidates:
            bits_mat = np.asarray([c["bits"] for c in kept], dtype=np.uint8).reshape(0, 64)
            for c in candidates:
                if len(kept) >= 1:
                    d = hamming_to_set(c["bits"], bits_mat)
                    if int(d.min()) <= HAMMING_MAX:
                        rejects["duplicate_phash"] += 1
                        continue
                kept.append(c)
                bits_mat = np.vstack([bits_mat, np.asarray(c["bits"], dtype=np.uint8)])

        cls_dir = out_dir / class_id
        cls_dir.mkdir(parents=True, exist_ok=True)
        for c in kept:
            dest = cls_dir / Path(c["file"]).name
            c["_img"].save(dest, "JPEG", quality=88, optimize=True, progressive=False)
            kept_all.append({
                "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "class_id": class_id,
                "zh": c.get("zh"),
                "sci": c.get("sci"),
                "obs_id": c.get("obs_id"),
                "photo_id": c.get("photo_id"),
                "observer": c.get("observer"),
                "observed_on": c.get("observed_on"),
                "license": c.get("license"),
                "license_url": c.get("license_url"),
                "source": "iNaturalist",
                "photo_page": c.get("photo_page"),
                "phash": f"{c['phash']:016x}",
                "width": c["metrics"]["w"],
                "height": c["metrics"]["h"],
                "bytes": dest.stat().st_size,
            })
        report["classes"][class_id] = {
            "input": len(items),
            "kept": len(kept),
            "rejects": dict(rejects),
        }
        print(f"  {class_id:<26} 读入 {len(items):>4}  保留 {len(kept):>4}  剔除 {dict(rejects)}")

    manifest_out = out_dir / "manifest.jsonl"
    with manifest_out.open("w", encoding="utf-8") as fh:
        for e in kept_all:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    report["total_kept"] = len(kept_all)
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    report_path = ROOT / "logs" / f"clean_report_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n保留合计 {len(kept_all)} 张 -> {manifest_out}")
    print(f"报告 -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
