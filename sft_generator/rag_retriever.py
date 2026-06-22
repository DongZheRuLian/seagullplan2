"""
RAG 检索模块：从 data/dnf-RUL 加载玩法文档，根据关键词召回。
第一版使用关键词匹配，简单可靠。
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List


def load_rule_docs(rule_dir: str = "data/dnf-RUL") -> List[dict]:
    """加载所有规则文档。"""
    docs = []
    if not os.path.isdir(rule_dir):
        raise FileNotFoundError(f"规则文档目录不存在: {rule_dir}")

    for path in sorted(glob.glob(os.path.join(rule_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        doc["_path"] = path
        docs.append(doc)
    return docs


# 关键词 → 应该召回的文档 category
KEYWORD_TO_CATEGORY = {
    # 怪物相关
    "火焰怪": ["monster_counter_strategy"],
    "冰晶怪": ["monster_counter_strategy"],
    "哥布林": ["monster_counter_strategy"],
    "牛头怪": ["monster_counter_strategy"],
    "猫妖": ["monster_counter_strategy"],
    "杀虫": ["monster_counter_strategy"],
    "远程怪": ["monster_counter_strategy"],
    "近战怪": ["monster_counter_strategy"],
    "Boss": ["monster_counter_strategy", "decision_rules"],
    "灼伤": ["monster_counter_strategy"],
    "减速": ["monster_counter_strategy"],
    # 技能相关
    "陨石术": ["skill_strategy"],
    "火球术": ["skill_strategy"],
    "烈焰冲击": ["skill_strategy"],
    "闪避": ["skill_strategy", "decision_rules"],
    "冷却": ["skill_strategy", "decision_rules"],
    # 通用策略
    "魔法师": ["class_playstyle", "skill_strategy"],
    "推图": ["class_playstyle"],
    "药水": ["decision_rules"],
    "保命": ["decision_rules"],
}


def retrieve_docs(
    monster_names: List[str],
    skill_states: Dict[str, dict],
    all_docs: List[dict],
    top_k: int = 4,
) -> List[dict]:
    """
    根据当前怪物和技能状态，召回相关玩法文档。

    策略：
    1. 永远召回"回答风格规范"（保证生成格式对）
    2. 根据怪物名/类型召回怪物打法文档
    3. 根据技能冷却状态召回技能策略/决策规则文档
    4. 永远召回"基础玩法"兜底
    """
    # 按 category 索引文档
    cat_index: Dict[str, list] = {}
    for doc in all_docs:
        cat = doc.get("category", "")
        cat_index.setdefault(cat, []).append(doc)

    retrieved_ids = set()
    retrieved = []

    def _add(category: str):
        for doc in cat_index.get(category, []):
            did = doc.get("doc_id", doc.get("_path"))
            if did not in retrieved_ids:
                retrieved_ids.add(did)
                retrieved.append(doc)

    # 1. 永远召回风格规范
    _add("response_guideline")

    # 2. 根据怪物名匹配
    for name in monster_names:
        for kw, cats in KEYWORD_TO_CATEGORY.items():
            if kw in name:
                for c in cats:
                    _add(c)

    # 3. 根据技能状态：如果有核心技能在冷却，召回技能策略和决策规则
    has_cd = any(
        s.get("status") == "cooldown"
        for s in skill_states.values()
    )
    if has_cd:
        _add("skill_strategy")
        _add("decision_rules")

    # 4. 兜底：基础玩法
    _add("class_playstyle")

    return retrieved[:top_k]


def format_docs_for_prompt(docs: List[dict]) -> str:
    """把召回的文档格式化为 prompt 可用的文本。"""
    parts = []
    for doc in docs:
        title = doc.get("title", doc.get("doc_id", ""))
        # 把整个文档内容序列化，但去掉内部路径字段
        content = {k: v for k, v in doc.items() if not k.startswith("_")}
        parts.append(f"【{title}】\n{json.dumps(content, ensure_ascii=False, indent=2)}")
    return "\n\n".join(parts)
