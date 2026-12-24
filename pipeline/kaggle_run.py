#!/usr/bin/env python3
"""把「上传数据 → 上传代码 → 跑 Kaggle Notebook → 取回产物」做成一条命令。

为什么用脚本来编排而不是手记命令：
  Kaggle 的 dataset/kernel 名字一写错就白等 30 分钟；这个脚本把 id、依赖的数据集、
  GPU 开关、超时轮询都写死，出错会明确告诉你停在哪一步。

前置：
  1. ~/.kaggle/kaggle.json 或 ~/.kaggle/access_token 已就位（账号须手机验证，否则写操作 403）
  2. venv 里装了 kaggle CLI（kaggle --version 能跑）

用法：
  python pipeline/kaggle_run.py upload         # 只建/更新两个数据集
  python pipeline/kaggle_run.py push           # 推 notebook 并跑到结束
  python pipeline/kaggle_run.py fetch          # 下载输出到 outputs/kaggle/
  python pipeline/kaggle_run.py all            # 三步串起来
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "export"
KAGGLE_DIR = ROOT / "kaggle"
USER = "goodyi"
DATA_ID = f"{USER}/plantlens-data"
CODE_ID = f"{USER}/plantlens-code"
KERNEL_ID = f"{USER}/plantlens-train"


def kaggle_bin() -> str:
    cand = ROOT / "venv" / "Scripts" / "kaggle.exe"
    if cand.exists():
        return str(cand)
    return "kaggle"


def run(args: list[str], timeout: int = 3600, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [kaggle_bin()] + args
    print(f"$ kaggle {' '.join(args)}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    if out:
        print(out[-1500:])
    if err:
        print("[stderr] " + err[-800:], file=sys.stderr)
    if check and p.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} 失败（退出码 {p.returncode}）")
    return p


def write_metadata() -> None:
    """dataset-metadata.json 两份 + kernel-metadata.json 一份，全部由脚本生成，避免手抄错。"""
    (EXPORT / "kaggle-data").mkdir(parents=True, exist_ok=True)
    (EXPORT / "kaggle-code").mkdir(parents=True, exist_ok=True)
    for folder, ds_id, title, lic in (
        ("kaggle-data", DATA_ID, "PlantLens Data (10 classes + other)", "CC-BY-NC-4.0"),
        ("kaggle-code", CODE_ID, "PlantLens Code", "MIT"),
    ):
        meta = {"title": title, "id": ds_id, "licenses": [{"name": lic}]}
        (EXPORT / folder / "dataset-metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    kmeta = {
        "id": KERNEL_ID,
        "title": "plantlens-train",
        "code_file": "train_plantlens.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [CODE_ID],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (KAGGLE_DIR / "kernel-metadata.json").write_text(
        json.dumps(kmeta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写 dataset-metadata.json ×2 与 kernel-metadata.json（id={KERNEL_ID}，GPU 开）")


def upload() -> None:
    write_metadata()
    for folder in ("kaggle-data", "kaggle-code"):
        p = run(["datasets", "create", "-p", str(EXPORT / folder)], check=False)
        if p.returncode != 0 and "already exists" in ((p.stderr or "") + (p.stdout or "")).lower():
            run(["datasets", "version", "-p", str(EXPORT / folder), "-m", "update from pipeline/kaggle_run.py"])


def push() -> None:
    write_metadata()
    run(["kernels", "push", "-p", str(KAGGLE_DIR)])
    deadline = time.time() + 3 * 3600
    while time.time() < deadline:
        p = run(["kernels", "status", KERNEL_ID], check=False)
        txt = ((p.stdout or "") + (p.stderr or "")).lower()
        if "complete" in txt:
            print("训练完成")
            return
        if "error" in txt or "failed" in txt or "cancel" in txt:
            raise SystemExit("Kaggle kernel 失败，先看 kaggle kernels output 的日志")
        print(f"… 还在跑（{int((deadline - time.time())/60)} 分钟剩余额度内），30 s 后再查")
        time.sleep(30)
    raise SystemExit("轮询超时：去 Kaggle 网页看这个 notebook 的状态")


def fetch() -> None:
    out = ROOT / "outputs" / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    run(["kernels", "output", KERNEL_ID, "-p", str(out)])
    print(f"产物已下载到 {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Kaggle 训练编排（上传/推送/取回）")
    ap.add_argument("step", choices=["upload", "push", "fetch", "all", "meta"])
    args = ap.parse_args()
    if args.step == "meta":
        write_metadata()
    elif args.step == "upload":
        upload()
    elif args.step == "push":
        push()
    elif args.step == "fetch":
        fetch()
    else:
        upload()
        push()
        fetch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
