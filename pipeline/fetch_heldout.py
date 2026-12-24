#!/usr/bin/env python3
"""取「留出负样本」：专门给验收用的猫/非目标植物图，**绝不进训练集**。

为什么单独写一个：自检标准要求「猫/椅子/截图各 20 张、拒识率 ≥80%」。
如果拿训练集里的猫去测，模型见过它们，测出来的数是虚的。
所以这里按 obs_id 跟训练清单比对，只保留训练集里没有的观察记录。

输出：data/other-test/<组>/<id>.jpg + 同名 manifest.jsonl

用法：
  python pipeline/fetch_heldout.py --per-group 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.inaturalist.org/v1/observations"
UA = "PlantLens-coursework/0.1"

GROUPS = [
    ("cat", "猫", "Felis catus"),
    ("plant", "非目标植物", "Acer saccharum"),        # 糖枫：不在 10 类里
]


def load_seen() -> set:
    seen = set()
    for f in (ROOT / "data" / "raw" / "inat" / "manifest.jsonl",
              ROOT / "data" / "clean" / "manifest.jsonl"):
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        seen.add(json.loads(line).get("obs_id"))
                    except json.JSONDecodeError:
                        pass
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "data" / "other-test"))
    args = ap.parse_args()

    out = Path(args.out)
    seen = load_seen()
    print(f"训练侧已用观察记录 {len(seen)} 条，本次排除它们")

    for group, zh, sci in GROUPS:
        gdir = out / group
        gdir.mkdir(parents=True, exist_ok=True)
        man = out / "manifest.jsonl"
        got, page = 0, 1
        while got < args.per_group and page <= 10:
            params = {"taxon_name": sci, "quality_grade": "research", "photos": "true",
                      "photo_license": "cc0,cc-by,cc-by-nc", "per_page": 100, "page": page,
                      "order_by": "id", "order": "desc"}   # 从最新的开始，避开早期已下载的
            url = f"{API}?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            data = json.loads(urllib.request.urlopen(req, timeout=40).read().decode())
            results = data.get("results") or []
            if not results:
                break
            for obs in results:
                if got >= args.per_group:
                    break
                if obs.get("id") in seen:
                    continue
                photos = [p for p in (obs.get("photos") or [])
                          if (p.get("license_code") or "").lower() in {"cc0", "cc-by", "cc-by-nc"}]
                if not photos:
                    continue
                ph = photos[0]
                purl = (ph.get("url") or "").replace("/square.jpg", "/medium.jpg")
                dest = gdir / f"{obs['id']}_{ph.get('id')}.jpg"
                if dest.exists():
                    continue
                try:
                    r2 = urllib.request.Request(purl, headers={"User-Agent": UA})
                    blob = urllib.request.urlopen(r2, timeout=60).read()
                    if len(blob) < 2048:
                        continue
                    dest.write_bytes(blob)
                except Exception:  # noqa: BLE001
                    continue
                entry = {"file": str(dest.relative_to(ROOT)).replace("\\", "/"), "group": group, "zh": zh,
                         "sci": sci, "obs_id": obs.get("id"), "photo_id": ph.get("id"),
                         "observer": (obs.get("user") or {}).get("login"),
                         "license": ph.get("license_code"),
                         "photo_page": f"https://www.inaturalist.org/photos/{ph.get('id')}",
                         "note": "held-out：不在训练清单里"}
                with man.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                got += 1
            page += 1
            time.sleep(1.0)
        print(f"  {group}({zh}) 取到 {got} 张 -> {gdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
