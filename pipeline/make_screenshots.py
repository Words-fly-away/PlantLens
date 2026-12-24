#!/usr/bin/env python3
"""负类素材：合成「手机界面截图」（第一版太潦草，这版按真实 App 版式重做）。

为什么仍然是合成而不是网络截图：
  · 版权：任意 App 截图不属于开放许可素材，抓来用违反项目「只用开放许可数据」的约束；
  · 隐私：真实截图常含个人信息（头像、手机号、聊天内容）。
  合成图的合法性与可复现性都成立，代价是「比真实截图干净」，这一点在证据里如实写明。

八种版式（聊天 / 相册九宫格 / 列表 / 设置 / 表格 / 对话框 / 文章 / 地图），
每种都带状态栏、标题栏、底部导航；配色、深色模式、文字块密度随机。

用法：
  python pipeline/make_screenshots.py --n 120 --seed 2024 --out <dir>
"""
from __future__ import annotations

import argparse
import colorsys
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def font(size: int):
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v)))
    return int(r * 255), int(g * 255), int(b * 255)


def chrome(d, rng, W, H, bg, fg, accent):
    """状态栏 + 标题栏 + 底部导航。"""
    d.rectangle([0, 0, W, int(H * 0.045)], fill=tuple(max(0, c - 10) for c in bg))
    d.text((int(W * 0.04), int(H * 0.010)), f"9:{rng.randint(10, 59)}", font=font(int(H * 0.019)), fill=fg)
    for i in range(3):
        d.rectangle([W - int(W * 0.10) + i * int(W * 0.028), int(H * 0.016),
                     W - int(W * 0.10) + i * int(W * 0.028) + int(W * 0.018), int(H * 0.016) + 5], fill=fg)
    d.text((int(W * 0.05), int(H * 0.075)), rng.choice(["首页", "相册", "消息", "设置", "详情", "发现"]),
           font=font(int(H * 0.028)), fill=fg)
    nav_y = int(H * 0.94)
    d.rectangle([0, nav_y, W, H], fill=tuple(max(0, c - 6) for c in bg))
    for i in range(4):
        cx = int(W * (0.14 + i * 0.24))
        col = accent if i == rng.randint(0, 3) else fg
        d.ellipse([cx - 8, nav_y + int(H * 0.016), cx + 8, nav_y + int(H * 0.016) + 16], fill=col)


def lay_chat(d, rng, W, H, bg, fg, accent, top, bot):
    y = top
    for _ in range(rng.randint(4, 7)):
        mine = rng.random() < 0.5
        w = int(W * rng.uniform(0.28, 0.62))
        h = int(H * rng.uniform(0.035, 0.075))
        x0 = W - w - int(W * 0.06) if mine else int(W * 0.06)
        col = accent if mine else tuple(min(255, c + 18) for c in bg)
        d.rounded_rectangle([x0, y, x0 + w, y + h], radius=12, fill=col)
        for k in range(rng.randint(1, 3)):
            d.rectangle([x0 + 12, y + 12 + k * 12, x0 + w - 12 - rng.randint(0, 40), y + 18 + k * 12],
                        fill=fg if not mine else (255, 255, 255))
        y += h + int(H * 0.014)
        if y > bot - h:
            break


def lay_grid(d, rng, W, H, bg, fg, accent, top, bot):
    n = rng.choice([3, 4])
    gap = 6
    size = (W - gap * (n + 1)) // n
    for r in range(rng.randint(2, 4)):
        for c in range(n):
            x, y = gap + c * (size + gap), top + r * (size + gap)
            if y + size > bot:
                return
            d.rectangle([x, y, x + size, y + size], fill=hsv(rng.random(), 0.35, 0.85))


def lay_list(d, rng, W, H, bg, fg, accent, top, bot):
    y = top
    for _ in range(rng.randint(6, 11)):
        h = int(H * 0.062)
        if y + h > bot:
            break
        d.rectangle([int(W * 0.05), y, W - int(W * 0.05), y + h], outline=tuple(c + 12 for c in bg) if max(bg) < 200 else (225, 225, 228))
        d.rounded_rectangle([int(W * 0.07), y + 8, int(W * 0.07) + h - 16, y + h - 8], radius=6, fill=accent)
        d.rectangle([int(W * 0.24), y + 14, int(W * 0.24) + rng.randint(int(W * 0.2), int(W * 0.45)), y + 14 + int(h * 0.26)], fill=fg)
        d.rectangle([int(W * 0.24), y + h // 2 + 4, int(W * 0.24) + rng.randint(int(W * 0.1), int(W * 0.3)), y + h // 2 + 4 + int(h * 0.18)], fill=tuple(min(255, c + 60) for c in bg))
        y += h + 4


def lay_settings(d, rng, W, H, bg, fg, accent, top, bot):
    y = top
    for _ in range(rng.randint(3, 5)):
        d.rectangle([int(W * 0.05), y, W - int(W * 0.05), y + int(H * 0.032)], fill=tuple(c - 8 for c in bg))
        y += int(H * 0.036)
        for _ in range(rng.randint(2, 4)):
            if y + int(H * 0.06) > bot:
                return
            d.rectangle([int(W * 0.05), y, W - int(W * 0.05), y + int(H * 0.055)],
                        outline=(230, 230, 232) if max(bg) > 200 else (60, 62, 66))
            d.rectangle([int(W * 0.07), y + int(H * 0.016), int(W * 0.07) + rng.randint(60, 180), y + int(H * 0.035)], fill=fg)
            # 开关
            sx = W - int(W * 0.14)
            on = rng.random() < 0.45
            d.rounded_rectangle([sx, y + int(H * 0.012), sx + int(W * 0.09), y + int(H * 0.042)],
                                radius=14, fill=accent if on else (200, 202, 206))
            d.ellipse([sx + (int(W * 0.05) if on else 3), y + int(H * 0.015),
                       sx + (int(W * 0.05) if on else 3) + int(W * 0.027), y + int(H * 0.015) + int(W * 0.027)],
                      fill=(255, 255, 255))
            y += int(H * 0.062)


def lay_table(d, rng, W, H, bg, fg, accent, top, bot):
    rows, cols = rng.randint(4, 9), rng.randint(3, 5)
    rh = (bot - top) // rows
    cw = (W - int(W * 0.1)) // cols
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(W * 0.05) + c * cw, top + r * rh
            d.rectangle([x0, y0, x0 + cw, y0 + rh],
                        outline=(210, 212, 216) if max(bg) > 200 else (70, 72, 78),
                        fill=accent if r == 0 else None)
            d.rectangle([x0 + 6, y0 + rh // 2 - 4, x0 + cw - 12, y0 + rh // 2 + 3],
                        fill=(255, 255, 255) if r == 0 else fg)


def lay_dialog(d, rng, W, H, bg, fg, accent, top, bot):
    bx0, by0 = int(W * 0.12), int((top + bot) / 2 - H * 0.16)
    bx1, by1 = W - int(W * 0.12), int((top + bot) / 2 + H * 0.16)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=16, fill=(250, 250, 252) if max(bg) > 200 else (44, 46, 50))
    d.rectangle([bx0 + 24, by0 + 28, bx1 - 24 - rng.randint(0, 120), by0 + 28 + 22], fill=(30, 30, 34) if max(bg) > 200 else (235, 235, 240))
    for k in range(rng.randint(2, 4)):
        d.rectangle([bx0 + 24, by0 + 70 + k * 26, bx1 - 24 - rng.randint(0, 160), by0 + 70 + k * 26 + 12],
                    fill=(120, 122, 128) if max(bg) > 200 else (150, 152, 158))
    d.rounded_rectangle([bx1 - 220, by1 - 66, bx1 - 24, by1 - 22], radius=10, fill=accent)
    d.rounded_rectangle([bx1 - 400, by1 - 66, bx1 - 240, by1 - 22], radius=10,
                        outline=(200, 200, 205) if max(bg) > 200 else (90, 92, 98))


def lay_article(d, rng, W, H, bg, fg, accent, top, bot):
    y = top
    d.rectangle([int(W * 0.06), y, W - int(W * 0.06), y + int(H * 0.16)], fill=hsv(rng.random(), 0.3, 0.8))
    y += int(H * 0.18)
    for para in range(rng.randint(3, 6)):
        d.rectangle([int(W * 0.06), y, W - int(W * 0.06) - rng.randint(0, 100), y + int(H * 0.022)], fill=fg)
        y += int(H * 0.030)
        for _ in range(rng.randint(2, 4)):
            if y > bot - int(H * 0.03):
                return
            d.rectangle([int(W * 0.06), y, W - int(W * 0.06) - rng.randint(0, 220), y + int(H * 0.013)],
                        fill=tuple(min(255, c + 70) for c in bg))
            y += int(H * 0.020)
        y += int(H * 0.012)


def lay_map(d, rng, W, H, bg, fg, accent, top, bot):
    d.rectangle([0, top, W, bot], fill=hsv(rng.random(), 0.12, 0.92))
    for _ in range(rng.randint(6, 12)):
        x0, y0 = rng.randint(0, W - 80), rng.randint(top, bot - 60)
        d.rectangle([x0, y0, x0 + rng.randint(40, 180), y0 + rng.randint(20, 90)],
                    fill=hsv(rng.random(), 0.2, 0.8))
    for _ in range(rng.randint(1, 3)):
        x, y = rng.randint(60, W - 60), rng.randint(top + 40, bot - 40)
        d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=accent)


LAYOUTS = [lay_chat, lay_grid, lay_list, lay_settings, lay_table, lay_dialog, lay_article, lay_map]


def main() -> int:
    ap = argparse.ArgumentParser(description="合成手机界面截图（八种版式）")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "inat" / "other-screenshot"))
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out.parent / "manifest.jsonl"
    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)

    for i in range(args.n):
        W, H = rng.choice([(540, 960), (720, 1280), (1080, 1920), (900, 1600), (800, 1400), (1170, 2532)])
        dark = rng.random() < 0.4
        hue = rng.random()
        bg = hsv(hue, rng.uniform(0.0, 0.12), rng.uniform(0.06, 0.16) if dark else rng.uniform(0.94, 1.0))
        fg = (235, 235, 240) if dark else (26, 28, 32)
        accent = hsv(hue + rng.uniform(0.25, 0.65), 0.72, 0.9 if dark else 0.8)

        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        chrome(d, rng, W, H, bg, fg, accent)
        top, bot = int(H * 0.12), int(H * 0.93)
        rng.choice(LAYOUTS)(d, rng, W, H, bg, fg, accent, top, bot)

        arr = np.asarray(img, dtype=np.int16) + nprng.integers(-5, 6, (H, W, 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        path = out / f"uicomp_{i:03d}.jpg"
        img.save(path, "JPEG", quality=rng.choice([78, 84, 90]))
        entry = {
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "class_id": "other-screenshot", "zh": "手机截图", "sci": "__screenshot__",
            "obs_id": f"synth-{args.seed}-{i:03d}", "photo_id": f"synth-{args.seed}-{i:03d}",
            "observer": f"synth-{args.seed}-{i:03d}", "observed_on": datetime.now(timezone.utc).date().isoformat(),
            "license": "own-work", "license_url": None, "photo_page": None, "obs_page": None,
            "source": "self-generated (Pillow 合成 UI 版式)",
            "bytes": path.stat().st_size,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"生成 {args.n} 张合成界面截图 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
