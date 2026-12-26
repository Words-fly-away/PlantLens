#!/usr/bin/env python3
"""PlantLens 的类别注册表操作。

类别顺序就是模型输出顺序。新类别只追加到现有列表末尾，保留旧类别和
负类的索引，避免历史模型与历史记录发生标签漂移。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def load_registry(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    spec = json.loads(p.read_text(encoding="utf-8"))
    validate_registry(spec)
    return spec


def validate_registry(spec: dict[str, Any]) -> None:
    classes = spec.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError("classes.json 必须包含非空 classes 数组")
    ids = [item.get("id") for item in classes]
    if ids != list(range(len(classes))):
        raise ValueError(f"类别 id 必须连续且与数组下标一致，实际为 {ids}")
    seen_zh: set[str] = set()
    seen_sci: set[str] = set()
    for item in classes:
        if not isinstance(item.get("zh"), str) or not item["zh"].strip():
            raise ValueError(f"类别缺少中文名：{item}")
        if not isinstance(item.get("sci"), str) or not item["sci"].strip():
            raise ValueError(f"类别缺少学名或负类标识：{item}")
        zh = item["zh"].strip()
        sci = item["sci"].strip().lower()
        if zh in seen_zh or sci in seen_sci:
            raise ValueError(f"类别重复：{item}")
        seen_zh.add(zh)
        seen_sci.add(sci)
    # 旧版 PlantLens 曾把 num_classes 写成“植物正类数量”，而 classes 数组还包含
    # 两个负类。读取时兼容这个历史格式，任何新发布的 registry 都会规范化为
    # 完整输出维度。
    declared = spec.get("num_classes")
    plant_count = sum(not str(item["sci"]).startswith("__") for item in classes)
    if declared not in (len(classes), plant_count):
        raise ValueError("num_classes 与 classes 数量不一致")


def append_plant_class(spec: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    """返回加入一个新植物后的副本，不修改传入对象。"""
    validate_registry(spec)
    zh = str(info.get("zh", "")).strip()
    sci = str(info.get("sci", "")).strip()
    if not zh or not sci:
        raise ValueError("新类别必须提供 zh 和 sci")
    for item in spec["classes"]:
        if item["zh"] == zh or item["sci"].lower() == sci.lower():
            raise ValueError(f"类别已存在：{zh} / {sci}")
    new_spec = json.loads(json.dumps(spec, ensure_ascii=False))
    entry = {
        "id": len(new_spec["classes"]),
        "zh": zh,
        "sci": sci,
        "family": info.get("family", ""),
        "bloom": info.get("bloom", ""),
        "features": info.get("features", ""),
        "similar": info.get("similar", ""),
        "habitat": info.get("habitat", ""),
    }
    new_spec["classes"].append(entry)
    new_spec["num_classes"] = len(new_spec["classes"])
    validate_registry(new_spec)
    return new_spec


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """同目录临时文件 + replace，避免进程中断留下半个 classes.json。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
