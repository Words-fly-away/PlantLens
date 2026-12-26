#!/usr/bin/env python3
"""步骤 5 的验收脚本：本地 ONNX 推理 + 与线上服务逐张比对 + 拒识率统计。

三种用法，对应三条自检标准：

1. 本地推理（拿到 Top-5，给证据文档用）
   python pipeline/infer_local.py --dir data/splits/test-20 --json out.json

2. 与线上服务比对（自检标准 1：Top-5 完全一致）
   python pipeline/infer_local.py --dir test-images --compare http://127.0.0.1:8000 --json cmp.json

3. 拒识率（自检标准 3：猫/椅子/截图各 20 张，拒识率 ≥80%）
   python pipeline/infer_local.py --dir data/other-test --reject-stats --json reject.json
   目录约定：data/other-test/cat/*.jpg  data/other-test/chair/*.jpg  data/other-test/screenshot/*.jpg

预处理只 import api/preprocess.py，和线上是同一份代码 —— 这也是标准 1 能过的前提。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
API = ROOT / "api"
sys.path.insert(0, str(API))
from preprocess import preprocess_many  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(target: Path, recursive: bool = True) -> list[Path]:
    if target.is_file():
        return [target]
    it = target.rglob("*") if recursive else target.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXT)


class LocalModel:
    def __init__(self, model_path: Path, classes_path: Path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.iname = self.sess.get_inputs()[0].name
        self.classes = json.loads(classes_path.read_text(encoding="utf-8"))["classes"]
        self.other_id = next((c["id"] for c in self.classes if c.get("sci") == "__other__"), None)

    def predict(self, paths: list[Path], threshold: float = 0.6) -> list[dict]:
        x = preprocess_many(paths)
        logits = self.sess.run(None, {self.iname: x})[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        out = []
        for p in probs:
            idx = np.argsort(-p)[:5]
            top5 = [{"id": int(i), "zh": self.classes[int(i)]["zh"], "prob": round(float(p[int(i)]), 4)} for i in idx]
            best = top5[0]
            is_other = (self.other_id is not None and best["id"] == self.other_id) or best["prob"] < threshold
            out.append({"top5": top5, "confidence": best["prob"], "is_other": bool(is_other)})
        return out


def post_predict(base: str, path: Path, timeout: int = 30) -> dict:
    """用标准库发 multipart，不额外装 requests。"""
    boundary = "----PlantLens" + uuid.uuid4().hex
    data = path.read_bytes()
    ctype = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        data, b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(f"{base.rstrip('/')}/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="本地推理 / 与线上服务比对 / 拒识率统计")
    ap.add_argument("--model", default=str(API / "model" / "efficientnet_b0_fp16.onnx"))
    ap.add_argument("--classes", default=str(API / "classes.json"))
    ap.add_argument("--dir", default="", help="图片文件或目录")
    ap.add_argument("--compare", default="", help="服务 base URL，如 http://127.0.0.1:8000")
    ap.add_argument("--reject-stats", action="store_true", help="按子目录统计拒识率（每个子目录=一类负样本）")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--json", default="", help="把结果写到这个文件")
    ap.add_argument("--no-recursive", action="store_true")
    args = ap.parse_args()

    if not args.dir:
        ap.error("必须给 --dir")
    target = Path(args.dir)
    images = list_images(target, recursive=not args.no_recursive)
    if not images:
        print(f"[错误] {target} 下没有图片")
        return 2

    lm = LocalModel(Path(args.model), Path(args.classes))
    t0 = time.perf_counter()
    local = lm.predict(images, args.threshold)
    local_ms = (time.perf_counter() - t0) * 1000
    print(f"[本地] {len(images)} 张，合计 {local_ms:.0f} ms，单张 {local_ms/len(images):.1f} ms")

    result = {
        "schema": "plantlens.infer_local/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": str(args.model),
        "n": len(images),
        "ms_per_image": round(local_ms / len(images), 2),
        "per_image": [{"file": str(p), **r} for p, r in zip(images, local)],
    }

    if args.compare:
        mism, agree, errs = 0, 0, []
        for p, lr in zip(images, local):
            try:
                sr = post_predict(args.compare, p)
            except Exception as exc:  # noqa: BLE001
                errs.append({"file": str(p), "error": f"{type(exc).__name__}: {exc}"})
                continue
            local_ids = [t["id"] for t in lr["top5"]]
            remote_ids = [t["id"] for t in sr.get("top5", [])]
            same = local_ids == remote_ids
            agree += int(same)
            if not same:
                mism += 1
                errs.append({"file": str(p), "local": local_ids, "service": remote_ids})
        result["compare"] = {"base": args.compare, "n": len(images), "exact_match": agree,
                             "mismatch": mism, "request_errors": len([e for e in errs if "error" in e]),
                             "details": errs[:20]}
        print(f"[比对] Top-5 完全一致 {agree}/{len(images)}，不一致 {mism}")

    if args.reject_stats:
        by_dir = defaultdict(lambda: {"n": 0, "rejected": 0})
        for p, r in zip(images, local):
            grp = p.parent.name if p.parent != target else p.stem.split("_")[0]
            by_dir[grp]["n"] += 1
            by_dir[grp]["rejected"] += int(r["is_other"])
        stats = {k: {**v, "reject_rate": round(v["rejected"] / max(1, v["n"]), 3)} for k, v in by_dir.items()}
        result["reject"] = {"threshold": args.threshold, "by_class": stats,
                            "meets_80pct": all(v["reject_rate"] >= 0.8 for v in stats.values())}
        print("[拒识] " + ", ".join(f"{k} {v['rejected']}/{v['n']}={v['reject_rate']:.0%}" for k, v in stats.items()))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[输出] {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
