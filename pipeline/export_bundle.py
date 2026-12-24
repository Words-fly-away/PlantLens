#!/usr/bin/env python3
"""把「Kaggle 需要的东西」打成两个包，省得在主人在网页上一层层点。

为什么用 ZIP_STORED：里面全是 JPEG，压缩率接近 0，但 stored 模式打包快一个数量级。

产出（默认 D:\\dsh-test\\work\\plantlens\\export\\）：
  plantlens-data.zip   data/clean/** + data/splits/*.csv + data/license_ledger.csv
  plantlens-code.zip   pipeline/** + api/{classes,preprocess,model,main}.py + kaggle/
  两个包都打印字节数与 sha256，方便上传后在 Kaggle 上核对

用法：
  python pipeline/export_bundle.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def add_dir(zf: zipfile.ZipFile, base: Path, arc_prefix: str, patterns: list[str]) -> int:
    n = 0
    for pat in patterns:
        for p in sorted(base.glob(pat)):
            if p.is_file() and p.name != "__pycache__":
                zf.write(p, f"{arc_prefix}/{p.relative_to(base)}")
                n += 1
    return n


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="打包 Kaggle 用的数据与代码")
    ap.add_argument("--out", default=str(ROOT / "export"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data_zip = out / "plantlens-data.zip"
    with zipfile.ZipFile(data_zip, "w", zipfile.ZIP_STORED) as zf:
        n = add_dir(zf, ROOT / "data" / "clean", "data/clean", ["**/*.jpg", "manifest.jsonl"])
        n += add_dir(zf, ROOT / "data" / "splits", "data/splits", ["*.csv"])
        n += add_dir(zf, ROOT / "data", "data", ["license_ledger.csv"])
    print(f"{data_zip}  {data_zip.stat().st_size/1e6:.1f} MB  {n} 个文件  sha256={sha256(data_zip)[:16]}…")

    code_zip = out / "plantlens-code.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        n = add_dir(zf, ROOT / "pipeline", "pipeline", ["*.py", "tests/*.py"])
        n += add_dir(zf, ROOT / "api", "api", ["*.py", "classes.json", "requirements.txt"])
        n += add_dir(zf, ROOT / "kaggle", "kaggle", ["*.ipynb"])
        n += add_dir(zf, ROOT / "bench", "bench", ["*.py"])
    print(f"{code_zip}  {code_zip.stat().st_size/1e4:.1f} KB  {n} 个文件  sha256={sha256(code_zip)[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
