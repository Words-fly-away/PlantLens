"""拒识判定：把 12 维概率压成「一个植物类」或「暂未识别」。

为什么要单独一个模块：线上服务、本地一致性校验、验收脚本三处都要用同一套判定规则，
一旦各写一遍，就会出现「服务说暂未识别、本地脚本说银杏」这种互相打架的结果。

判定顺序（按优先级，命中即返回）：

1. **负类占优**：负类概率之和 ≥ 植物类之和 → 归为「暂未识别」，
   并按 P(手机截图) 与 P(非目标植物) 的比例说明更可能是哪一类。
2. **植物类置信度不足**：最高的植物类 < 阈值（默认 0.60）→ 暂未识别。
3. **偏离正常分布**：植物类虽然最高，但
   · 最高植物类相对最强负类的领先幅度 < margin，或
   · 负类概率之和 ≥ neg_mass_limit
   认为「看起来像植物但证据不足」，同样把植物类输出归零，按负类比例说明原因。
4. 否则正常输出该植物类。

第 3 条就是需求里说的「明显偏离正常植物的计算结果就把植物类输出归 0」。
"""
from __future__ import annotations

NEG_SCREENSHOT = "__screenshot__"
NEG_PLANT = "__other_plant__"


def split_classes(classes: list[dict]) -> tuple[list[dict], list[dict]]:
    plants = [c for c in classes if not str(c.get("sci", "")).startswith("__")]
    negs = [c for c in classes if str(c.get("sci", "")).startswith("__")]
    return plants, negs


def decide(probs, classes: list[dict], threshold: float = 0.6,
           margin: float = 0.15, neg_mass_limit: float = 0.55) -> dict:
    """probs: 与 classes 等长的一维概率数组（已 softmax）。"""
    plants, negs = split_classes(classes)
    plant_ids = [c["id"] for c in plants]
    neg_ids = [c["id"] for c in negs]

    plant_probs = {i: float(probs[i]) for i in plant_ids}
    neg_probs = {i: float(probs[i]) for i in neg_ids}
    plant_mass = sum(plant_probs.values())
    neg_mass = sum(neg_probs.values())

    best_plant_id = max(plant_probs, key=plant_probs.get) if plant_probs else -1
    best_plant_p = plant_probs.get(best_plant_id, 0.0)
    best_neg_id = max(neg_probs, key=neg_probs.get) if neg_probs else -1
    best_neg_p = neg_probs.get(best_neg_id, 0.0)

    def neg_ratio() -> dict:
        total = plant_mass and (neg_mass + best_neg_p) or (neg_mass or 1.0)
        denom = neg_mass if neg_mass > 0 else 1.0
        shot = neg_probs.get(next((c["id"] for c in negs if c["sci"] == NEG_SCREENSHOT), -1), 0.0)
        otherp = neg_probs.get(next((c["id"] for c in negs if c["sci"] == NEG_PLANT), -1), 0.0)
        return {
            "screenshot": round(shot / denom, 4),
            "non_plant": round(otherp / denom, 4),
        }

    def top5() -> list[dict]:
        idx = sorted(range(len(probs)), key=lambda i: -probs[i])[:5]
        out = []
        for i in idx:
            c = classes[i]
            out.append({"id": int(i), "zh": c.get("zh"), "sci": c.get("sci"),
                        "prob": round(float(probs[i]), 4),
                        "is_negative": str(c.get("sci", "")).startswith("__")})
        return out

    base = {
        "confidence": round(best_plant_p if plant_mass >= neg_mass else best_neg_p, 4),
        "top5": top5(),
        "plant_mass": round(plant_mass, 4),
        "neg_mass": round(neg_mass, 4),
        "negative_ratio": neg_ratio(),
    }

    # 1. 负类占优
    if neg_mass >= plant_mass:
        kind = "手机截图" if base["negative_ratio"]["screenshot"] >= base["negative_ratio"]["non_plant"] else "非目标植物"
        return {**base, "label": -1, "label_zh": "暂未识别", "is_other": True,
                "predicted_negative": kind,
                "reason": f"负类占优（负类 {neg_mass:.2f} ≥ 植物类 {plant_mass:.2f}），更像「{kind}」"}

    # 2. 植物类置信度不足
    if best_plant_p < threshold:
        return {**base, "label": -1, "label_zh": "暂未识别", "is_other": True,
                "predicted_negative": None,
                "reason": f"最高植物类置信度 {best_plant_p:.3f} < 阈值 {threshold}"}

    # 3. 偏离正常分布（看起来像植物，但证据不足）
    lead = best_plant_p - best_neg_p
    if lead < margin or neg_mass >= neg_mass_limit:
        kind = "手机截图" if base["negative_ratio"]["screenshot"] >= base["negative_ratio"]["non_plant"] else "非目标植物"
        why = (f"植物类领先负类仅 {lead:.3f} < {margin}" if lead < margin
               else f"负类概率合计 {neg_mass:.2f} ≥ {neg_mass_limit}")
        return {**base, "label": -1, "label_zh": "暂未识别", "is_other": True,
                "predicted_negative": kind,
                "zeroed_plant_id": int(best_plant_id),
                "zeroed_plant_prob": round(best_plant_p, 4),
                "reason": f"植物类输出已归 0：{why}，更像「{kind}」"}

    # 4. 正常输出
    c = classes[best_plant_id]
    return {**base, "label": int(best_plant_id), "label_zh": c.get("zh"), "is_other": False,
            "predicted_negative": None, "reason": None}
