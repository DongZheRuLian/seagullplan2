"""
自动质量检查：对 V4-Pro 生成的样本做规则校验。
"""

from __future__ import annotations

from typing import Dict, List, Set


def check_sample(
    sample: dict,
    skill_state: dict,
    known_monsters: Set[str],
    low_confidence_monsters: Set[str],
) -> dict:
    """
    对单条生成样本做自动质量检查。

    返回：
    {
        "passed": bool,
        "warnings": [str, ...]
    }
    """
    warnings = []
    answer = sample.get("answer", "")
    question_type = sample.get("question_type", "")

    # 1. 检查是否建议使用冷却中的技能
    cd_skills = [
        name for name, state in skill_state.items()
        if state.get("status") == "cooldown"
    ]
    for skill_name in cd_skills:
        # 检查回答是否在"建议"部分提到了冷却技能且暗示可以使用
        if "建议" in answer:
            suggestion_part = answer.split("建议")[-1] if "建议" in answer else ""
            if skill_name in suggestion_part and "等" not in suggestion_part.split(skill_name)[0][-10:]:
                # 如果不是"等XX转好"这种说法，可能是误建议
                if f"用{skill_name}" in suggestion_part or f"释放{skill_name}" in suggestion_part:
                    warnings.append(f"answer_suggests_cooldown_skill:{skill_name}")

    # 2. 回答中出现未识别到的怪物名称
    for word in answer.split():
        pass  # 简单检查在下面用更好的方式

    # 用 known_monsters 检查
    common_monster_names = {"火焰怪", "冰晶怪", "哥布林", "牛头怪", "猫妖", "杀虫",
                           "Boss", "小怪", "精英怪", "远程怪", "近战怪"}
    mentioned_monsters = [m for m in common_monster_names if m in answer]
    for m in mentioned_monsters:
        if m not in known_monsters and m not in {"小怪", "精英怪", "远程怪", "近战怪", "Boss"}:
            warnings.append(f"answer_mentions_undetected_monster:{m}")

    # 3. 回答完全没有提到当前怪物或技能状态
    has_monster_ref = any(m in answer for m in known_monsters) if known_monsters else True
    has_skill_ref = any(name in answer for name in skill_state.keys())
    if not has_monster_ref and not has_skill_ref:
        warnings.append("answer_missing_monster_and_skill_state")

    # 4. 低置信度怪物被非常肯定地描述
    confident_phrases = ["一定是", "就是", "确定是", "明显是"]
    for monster in low_confidence_monsters:
        for phrase in confident_phrases:
            if f"{phrase}{monster}" in answer or f"{monster}{phrase}" in answer:
                warnings.append(f"low_confidence_monster_described_confidently:{monster}")

    # 5. 回答没有"观察/判断/建议"结构
    has_observe = "观察" in answer or "观察：" in answer
    has_judge = "判断" in answer or "判断：" in answer
    has_suggest = "建议" in answer or "建议：" in answer
    if not (has_observe and has_judge and has_suggest):
        warnings.append("answer_missing_observation_judgment_suggestion_structure")

    # 6. 回答太泛
    generic_phrases = ["释放技能攻击敌人", "使用技能打怪", "用技能消灭敌人"]
    for phrase in generic_phrases:
        if phrase in answer:
            warnings.append("answer_too_generic")
            break

    # 7. 回答和问题类型不匹配
    if question_type == "visual_observation" and "敌人" not in answer and "怪" not in answer:
        warnings.append("answer_question_type_mismatch")
    if question_type == "skill_state" and not has_skill_ref:
        warnings.append("answer_question_type_mismatch:skill_state_but_no_skill_mentioned")

    return {
        "passed": len(warnings) == 0,
        "warnings": warnings,
    }


def check_all_samples(
    samples: List[dict],
    skill_state: dict,
    known_monsters: Set[str],
    low_confidence_monsters: Set[str],
) -> List[dict]:
    """对所有生成样本做质量检查，返回带 auto_check 的样本列表。"""
    results = []
    for sample in samples:
        check = check_sample(sample, skill_state, known_monsters, low_confidence_monsters)
        sample["auto_check"] = check
        results.append(sample)
    return results
