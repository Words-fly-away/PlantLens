"""预处理：训练、本地校验、线上服务**共用这一份**。

第 1 条自检标准（「同一张图，服务返回与本地脚本一致，Top-5 完全一致」）能不能过，
取决于这一步有没有第二份实现。所以 api/preprocess.py 是唯一实现，pipeline/ 下的
脚本一律 `sys.path.insert(0, 'api')` 之后 import 它，不允许抄第二份。

流水线（03 手册步骤 5 第 2 点）：
  EXIF 方向纠正 → 短边缩到 288（保持比例）→ 中心裁 256 → /255 → ImageNet 均值方差
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE = 256
RESIZE_SIDE = 288                      # 先缩到短边 288，再中心裁 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _load(src) -> Image.Image:
    """src 可以是路径/bytes/file-like；统一成 RGB 且已纠正 EXIF 方向。"""
    if isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    elif isinstance(src, (str, Path)):
        im = Image.open(src)
    else:
        im = Image.open(src)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def to_tensor(im: Image.Image, size: int = INPUT_SIZE, resize_side: int = RESIZE_SIDE) -> np.ndarray:
    """PIL 图 → (1,3,size,size) float32，已归一化。"""
    w, h = im.size
    scale = resize_side / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - size) // 2
    top = (nh - size) // 2
    im = im.crop((left, top, left + size, top + size))
    arr = np.asarray(im, dtype=np.float32) / 255.0          # (H,W,3)
    arr = arr.transpose(2, 0, 1)[None, ...]                  # (1,3,H,W)
    return (arr - MEAN) / STD


def preprocess(src) -> np.ndarray:
    """一步到位：任意来源 → 模型输入张量。"""
    return to_tensor(_load(src))


def preprocess_many(paths, size: int = INPUT_SIZE) -> np.ndarray:
    return np.concatenate([to_tensor(_load(p), size=size) for p in paths], axis=0)
