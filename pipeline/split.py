#!/usr/bin/env python3
"""步骤 2 的划分 + 许可证台账。

硬约束 6 的两句都在这里落地：
  · 「测试集必须与训练集按物种隔离」——本项目 10 类**每类都要有测试集**，所以字面上的
    「同一物种不跨集合」是做不到的（那样就没法算分类指标）。手册第 2 步给了口径：
    「按拍摄者/来源批次切分，而不是随机切」。因此这里的隔离 = **拍摄者隔离**：
    同一个观察者（拍摄者）拍的照片只进一个集合，同一株植物不会被切成两半；
    划分后还会断言「train 与 test 的观察者集合无交集」。
  · 「逐张登记来源与许可证」——输出 license_ledger.csv，一行一张图，含 split 列。

输出：
  data/splits/train.csv  val.csv  test.csv   # path,label,class_zh,sci,observer,license,obs_id,source
  data/license_ledger.csv                    # file,source,url,license,date,observer,split,...
  logs/split_report.json

用法：
  python pipeline/split.py --train 150 --val 40 --test 40 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
SPLITS = ROOT / "data" / "splits"



def load_manifest(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def assign_split(groups: list[dict], n_val: int, n_test: int, rng: random.Random) -> dict:
    """按观察者分组分配。返回 {observer: 'val'|'test'|'train'}。

    策略：小组优先填 val / test（这样 40 张能精确凑出、不浪费大组），
    剩下的全部进 train。任何一组都不会被拆开。
    """
    groups = list(groups)
    rng.shuffle(groups)
    groups.sort(key=lambda g: len(g["items"]))     # 小组在前，shuffle 保证同尺寸组顺序随机
    used: set[str] = set()
    out: dict[str, str] = {}

    def fill(bucket: str, need: int):
        acc = 0
        for g in groups:
            if acc >= need:
                break
            if g["observer"] in used:
                continue
            take = len(g["items"])
            if acc + take > need:
                # 放不下就跳过：只有「当前还是 0」且后面没有更小的组可用时，才允许超量吞下
                if acc > 0 or take > need:
                    continue
            used.add(g["observer"])
            out[g["observer"]] = bucket
            acc += take
        return acc

    got_test = fill("test", n_test)
    got_val = fill("val", n_val)
    for g in groups:
        if g["observer"] not in used:
            used.add(g["observer"])
            out[g["observer"]] = "train"
    return {"map": out, "test": got_test, "val": got_val}


def build_splits(entries: list[dict], n_train: int, n_val: int, n_test: int, seed: int = 42,
                 global_isolation: bool = False) -> tuple[dict, dict]:
    """把清洗后的 manifest 切成 train/val/test 并生成报告。main() 与单元测试都走这里。

    负类的 10 个子目录（other-cat / other-screenshot / …）在划分时**合并成一组**，
    否则每个子目录各占 40 张验证图，负类会把正类挤掉。

    返回 (rows, report)。rows = {"train": [...], "val": [...], "test": [...]}。
    """
    rng = random.Random(seed)

    def split_key(class_id: str) -> str:
        """把 15 个负类子目录归成两组：截图 / 非目标植物（两者是不同的输出类别）。"""
        cid = str(class_id)
        if cid.startswith("other-screenshot"):
            return "neg-shot"
        if cid.startswith("other"):
            return "other"
        return cid

    by_class = defaultdict(list)
    for e in entries:
        by_class[split_key(e["class_id"])].append(e)

    rows = {"train": [], "val": [], "test": []}
    report = {"seed": seed, "isolation": "observer-disjoint", "global_isolation": global_isolation, "classes": {}}
    globally_used: set[str] = set()      # 跨类也不复用的观察者（严格模式）

    for key in sorted(by_class):
        items = by_class[key]
        if key == "neg-shot":
            cid, zh, sci = 10, "手机截图", "__screenshot__"
        elif key == "other":
            cid, zh, sci = 11, "非目标植物", "__other_plant__"
        else:
            head = key.split("-")[0]
            cid = int(head) if head.isdigit() else -1
            zh = items[0].get("zh")
            sci = items[0].get("sci")

        groups_by_obs = defaultdict(list)
        for it in items:
            groups_by_obs[it.get("observer") or f"_anon_{it['photo_id']}"].append(it)
        groups = [{"observer": obs, "items": its} for obs, its in groups_by_obs.items()]
        if global_isolation:
            groups = [g for g in groups if g["observer"] not in globally_used]

        res = assign_split(groups, n_val, n_test, rng)
        split_of = res["map"]
        used_before = set(globally_used)
        counts = {"train": 0, "val": 0, "test": 0}
        dropped = 0
        for it in items:
            obs = it.get("observer") or f"_anon_{it['photo_id']}"
            if global_isolation and obs in used_before:
                dropped += 1        # 这个拍摄者已经在前面的类里用过了，严格模式下不再复用
                continue
            sp = split_of.get(obs, "train")
            counts[sp] += 1
            rows[sp].append({
                "path": it["file"], "label": cid, "class_zh": zh, "sci": sci, "observer": obs,
                "license": it.get("license"), "obs_id": it.get("obs_id"),
                "source": it.get("source", "iNaturalist"), "phash": it.get("phash"), "split": sp,
            })
        if global_isolation:
            globally_used |= {g["observer"] for g in groups}

        obs_sets = {sp: {r["observer"] for r in rows[sp] if r["class_zh"] == zh} for sp in rows}
        assert not (obs_sets["train"] & obs_sets["test"]), f"{zh}: train/test 观察者有交集"
        assert not (obs_sets["train"] & obs_sets["val"]), f"{zh}: train/val 观察者有交集"
        assert not (obs_sets["val"] & obs_sets["test"]), f"{zh}: val/test 观察者有交集"

        report["classes"][zh] = {
            "label": cid, "sci": sci, "available": len(items), "dropped_global": dropped,
            "train": counts["train"], "val": counts["val"], "test": counts["test"],
            "observers": {k: len(v) for k, v in obs_sets.items()},
            "meets_target": counts["train"] >= n_train and counts["val"] >= n_val and counts["test"] >= n_test,
        }
    return rows, report


def main() -> int:
    ap = argparse.ArgumentParser(description="按拍摄者隔离划分 train/val/test 并生成许可证台账")
    ap.add_argument("--manifest", default=str(CLEAN / "manifest.jsonl"))
    ap.add_argument("--classes", default=str(ROOT / "api" / "classes.json"))
    ap.add_argument("--train", type=int, default=150)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--global-isolation", action="store_true",
                    help="严格模式：同一拍摄者在所有类里只进一个集合（默认只保证类内不重叠）")
    args = ap.parse_args()

    entries = load_manifest(Path(args.manifest))
    print(f"读入清洗后 manifest {len(entries)} 条")

    rows, report = build_splits(entries, args.train, args.val, args.test, args.seed,
                                global_isolation=args.global_isolation)
    for zh, info in report["classes"].items():
        print(f"  {zh:<6}({info['sci']:<26}) 可用 {info['available']:>4} → "
              f"train {info['train']:>3} / val {info['val']:>3} / test {info['test']:>3}  "
              f"观察者 {info['observers']['train']}/{info['observers']['val']}/{info['observers']['test']}")
    SPLITS.mkdir(parents=True, exist_ok=True)
    fields = ["path", "label", "class_zh", "sci", "observer", "license", "obs_id", "source", "phash"]
    for sp in ("train", "val", "test"):
        with (SPLITS / f"{sp}.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows[sp]:
                w.writerow(r)

    ledger = ROOT / "data" / "license_ledger.csv"
    all_rows = [r for sp in ("train", "val", "test") for r in rows[sp]]
    ledger_fields = ["file", "source", "url", "license", "date", "observer", "obs_id", "class_zh", "sci", "split", "phash"]
    with ledger.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ledger_fields)
        for r in all_rows:
            w.writerow([r["path"], r["source"], f"https://www.inaturalist.org/photos/{r['obs_id']}",
                        r["license"], "", r["observer"], r["obs_id"], r["class_zh"], r["sci"], r["split"], r["phash"]])

    report["totals"] = {sp: len(rows[sp]) for sp in rows}
    report["ledger_rows"] = len(all_rows)
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    rp = ROOT / "logs" / f"split_report_{datetime.now():%Y%m%d_%H%M%S}.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n合计 train {len(rows['train'])} / val {len(rows['val'])} / test {len(rows['test'])}")
    print(f"台账 {ledger}（{len(all_rows)} 行）")
    print(f"报告 {rp}")
    missing = [k for k, v in report["classes"].items() if not v["meets_target"]]
    if missing:
        print(f"[警告] 未达 150/40/40 的类：{', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
