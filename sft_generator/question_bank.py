"""
问题库 + 选择逻辑。
每张图片随机选 4 个问题，保证覆盖面。
"""

import random
from typing import List

QUESTION_BANK = [
    {
        "question_type": "visual_observation",
        "question": "当前画面里主要有什么敌人？",
        "focus": ["monster_state", "monster_position", "monster_type"],
        "category": "monster",
    },
    {
        "question_type": "monster_priority",
        "question": "当前最需要优先处理的敌人是谁？为什么？",
        "focus": ["monster_state", "monster_effect", "danger_points"],
        "category": "monster",
    },
    {
        "question_type": "skill_state",
        "question": "当前技能状态适合打爆发吗？",
        "focus": ["skill_state", "cooldown", "core_skill"],
        "category": "skill",
    },
    {
        "question_type": "fight_decision",
        "question": "这波能不能直接贴身打？",
        "focus": ["monster_state", "skill_state", "player_risk"],
        "category": "strategy",
    },
    {
        "question_type": "strategy",
        "question": "这波怎么打更稳？",
        "focus": ["monster_state", "skill_state", "playstyle_rules"],
        "category": "strategy",
    },
    {
        "question_type": "resource_decision",
        "question": "当前药水和技能状态下，应该保守一点还是继续输出？",
        "focus": ["hp_potion", "mp_potion", "skill_state", "risk"],
        "category": "skill",
    },
]


def select_questions(n: int = 4) -> List[dict]:
    """
    随机选 n 个问题，保证覆盖：
    - 至少 1 个怪物相关
    - 至少 1 个技能相关
    - 至少 1 个综合策略
    """
    monster_qs = [q for q in QUESTION_BANK if q["category"] == "monster"]
    skill_qs = [q for q in QUESTION_BANK if q["category"] == "skill"]
    strategy_qs = [q for q in QUESTION_BANK if q["category"] == "strategy"]

    selected = []

    # 保证每个类别至少 1 个
    selected.append(random.choice(monster_qs))
    selected.append(random.choice(skill_qs))
    selected.append(random.choice(strategy_qs))

    # 剩余从未选中的问题里随机补
    remaining = [q for q in QUESTION_BANK if q not in selected]
    need = n - len(selected)
    if need > 0 and remaining:
        selected.extend(random.sample(remaining, min(need, len(remaining))))

    random.shuffle(selected)
    return selected[:n]
