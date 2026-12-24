"""PlantLens 视觉记忆库（Few-Shot 即时纠错检索）。

原理：
  管理员在后台审核通过一条带原图的纠错反馈后，系统为该图提取融合特征向量：
    1) 低层视觉空间 + 颜色直方图特征（16×16 RGB 网格 + 每通道 16-bin 颜色直方图）
    2) ONNX 模型语义概率向量（22 维 softmax 分布）
  两路特征各自 L2 归一化后加权拼接，存入 SQLite。
  后续识别未知照片时，若与已审核样本的余弦相似度 >= 阈值（默认 0.88），
  立即采纳人工审核后的正确标签，实现「审核通过即刻见效」。
"""
from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def strip_exif_jpeg(raw_bytes: bytes, max_side: int = 640) -> bytes:
    """剥离 EXIF 隐私信息并转为标准 RGB JPEG（用于反馈原图安全留存）。"""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=88)
    return out.getvalue()


def extract_embedding(raw_bytes: bytes, probs: np.ndarray | None = None) -> list[float]:
    """提取 L2 归一化融合特征向量（耗时 < 3 ms，纯 NumPy + Pillow）。"""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    # 1. 16x16 空间结构特征 (768 维)
    small = np.asarray(im.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    spatial = small.reshape(-1)
    spatial = spatial - spatial.mean()
    s_norm = float(np.linalg.norm(spatial))
    if s_norm > 1e-6:
        spatial = spatial / s_norm

    # 2. 颜色直方图特征 (3 x 16 = 48 维)
    arr = np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
    hists = [np.histogram(arr[:, :, ch], bins=16, range=(0, 256))[0].astype(np.float32) for ch in range(3)]
    color = np.concatenate(hists)
    c_norm = float(np.linalg.norm(color))
    if c_norm > 1e-6:
        color = color / c_norm

    # 3. ONNX 语义概率分布特征 (22 维)
    if probs is not None:
        sem = np.asarray(probs, dtype=np.float32).reshape(-1)
        p_norm = float(np.linalg.norm(sem))
        if p_norm > 1e-6:
            sem = sem / p_norm
    else:
        sem = np.zeros(22, dtype=np.float32)

    fused = np.concatenate([spatial * 0.55, color * 0.30, sem * 0.15]).astype(np.float32)
    f_norm = float(np.linalg.norm(fused))
    if f_norm > 1e-6:
        fused = fused / f_norm
    return [round(float(v), 5) for v in fused]


def match_memory(
    query_emb: list[float],
    approved_entries: list[dict[str, Any]],
    threshold: float = 0.88,
) -> dict[str, Any] | None:
    """在已审核记忆库中检索最相似样本；超过阈值则命中返回。"""
    if not approved_entries or not query_emb:
        return None
    q = np.asarray(query_emb, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm < 1e-6:
        return None
    q = q / q_norm

    best_sim = -1.0
    best_item = None
    for item in approved_entries:
        emb = item.get("embedding")
        if not emb or len(emb) != len(query_emb):
            continue
        v = np.asarray(emb, dtype=np.float32)
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-6:
            continue
        sim = float(np.dot(q, v / v_norm))
        if sim > best_sim:
            best_sim = sim
            best_item = item

    if best_item is not None and best_sim >= threshold:
        return {
            "feedback_id": best_item["id"],
            "label": best_item["suggested_label"],
            "similarity": round(best_sim, 4),
            "reviewer": best_item.get("reviewer"),
        }
    return None
