#!/usr/bin/env python3
"""步骤 1 的机器核对：逐个候选学名去 iNaturalist 问「有多少张可用于训练的照片」。

为什么先探测再下载：03 手册步骤 1 的完成标志是「每类可用张数」，先用一次
1 条记录的查询拿 total_results，比下载 4000 张再发现某类只有 30 张便宜得多。

用法：
  python pipeline/inat_probe.py                # 只探测，不下载
  python pipeline/inat_probe.py --json out.json

只依赖标准库（urllib），所以系统 Python 3.14 也能直接跑。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

API = "https://api.inaturalist.org/v1/observations"
UA = "PlantLens-coursework/0.1 (student project; contact: project team)"
# 只统计能逐张登记许可证的照片：CC0 / CC-BY / CC-BY-NC
PHOTO_LICENSE = "cc0,cc-by,cc-by-nc"

# (类 id, 中文名, [候选学名，第一个是首选])
TAXA = [
    (0, "银杏", ["Ginkgo biloba"]),
    (1, "桂花", ["Osmanthus fragrans", "Osmanthus americanus"]),
    (2, "月季", ["Rosa chinensis", "Rosa luciae"]),
    (3, "荷花", ["Nelumbo nucifera"]),
    (4, "向日葵", ["Helianthus annuus"]),
    (5, "蒲公英", ["Taraxacum mongolicum", "Taraxacum officinale"]),
    (6, "白车轴草", ["Trifolium repens"]),
    (7, "绣球", ["Hydrangea macrophylla"]),
    (8, "玉兰", ["Magnolia denudata", "Magnolia liliiflora", "Magnolia x soulangeana"]),
    (9, "常春藤", ["Hedera helix", "Hedera hibernica"]),
]

# 负类候选：猫 + 不在 10 类里的常见植物（手册里「最重要」的那一档）
OTHER_TAXA = [
    ("other-cat", "猫", ["Felis catus"]),
    ("other-tomato", "番茄", ["Solanum lycopersicum"]),
    ("other-maize", "玉米", ["Zea mays"]),
    ("other-lavender", "薰衣草", ["Lavandula angustifolia"]),
    ("other-pepper", "辣椒", ["Capsicum annuum"]),
    ("other-oak", "橡树", ["Quercus robur"]),
    ("other-maple", "挪威槭", ["Acer platanoides"]),
    ("other-pine", "欧洲赤松", ["Pinus sylvestris"]),
    ("other-fern", "蕨", ["Polystichum munitum"]),
    ("other-moss", "苔藓", ["Bryum argenteum"]),
]


def count(taxon_name: str, retries: int = 3) -> dict:
    """返回该学名在 research grade + 有 CC 照片条件下的观察数。"""
    params = {
        "taxon_name": taxon_name,
        "quality_grade": "research",
        "photos": "true",
        "photo_license": PHOTO_LICENSE,
        "per_page": 1,
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            total = payload.get("total_results")
            return {"ok": True, "total": int(total) if total is not None else None, "url": url}
        except Exception as exc:  # noqa: BLE001 - 探测脚本要能把任何失败写进结果
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "total": None, "url": url, "error": last_err}


def main() -> int:
    ap = argparse.ArgumentParser(description="探测 iNaturalist 上各候选类的可用照片数")
    ap.add_argument("--json", default="", help="把结果另存为 JSON")
    ap.add_argument("--sleep", type=float, default=1.0, help="每次请求间隔秒数（默认 1.0，别把 API 打疼）")
    args = ap.parse_args()

    rows = []
    groups = [("10 类 · 首选", [(cid, zh, cands) for cid, zh, cands in TAXA]),
              ("负类 other", [(-1, zh, cands) for _, zh, cands in OTHER_TAXA])]

    for group_name, items in groups:
        print(f"\n=== {group_name} ===")
        for cid, zh, cands in items:
            for rank, sci in enumerate(cands):
                res = count(sci)
                total = res.get("total")
                rows.append({
                    "class_id": cid,
                    "zh": zh,
                    "sci": sci,
                    "rank": "首选" if rank == 0 else f"备选{rank}",
                    "total": total,
                    "ok": res["ok"],
                    "error": res.get("error"),
                    "queried_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "query": res["url"],
                })
                flag = "ERR" if not res["ok"] else ("不足250" if (total or 0) < 250 else "可用")
                print(f"  {zh:<6} {sci:<28} {str(total):>7}  {flag}")
                time.sleep(args.sleep)
                if res["ok"] and (total or 0) >= 250:
                    break  # 首选就够了，不必再查备选

    usable = [r for r in rows if (r["total"] or 0) >= 250]
    print(f"\n可用（≥250 张）候选：{len(usable)} 条")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"queried_at": rows[0]["queried_at"] if rows else None,
                       "photo_license": PHOTO_LICENSE, "rows": rows}, fh, ensure_ascii=False, indent=2)
        print(f"已写入 {args.json}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
