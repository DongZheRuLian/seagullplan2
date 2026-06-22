"""
怪物知识库（KB）模块
- 加载 data/monster_kb/ 下所有 JSON 文档
- 提供：
    1. 按 monster_id 精确检索
    2. 输入视觉 RAG 的 final_prediction（含 vote_detail / 各 crop 的 topk）
       自动判定置信度等级，返回结构化的"知识 + 置信度"

输出格式严格对齐 玩法文档第七章 retrieved_monster_knowledge
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional


# -------------------------------------------------------------------
# 加载知识库
# -------------------------------------------------------------------
def load_monster_kb(kb_dir: str = "data/monster_kb") -> Dict[str, dict]:
    """
    遍历 kb_dir 下所有 *.json，按 monster_id 索引返回。
    """
    kb: Dict[str, dict] = {}
    if not os.path.isdir(kb_dir):
        raise FileNotFoundError(f"monster_kb dir not found: {kb_dir}")

    for path in sorted(glob.glob(os.path.join(kb_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        mid = doc.get("monster_id")
        if not mid:
            print(f"[kb] skip {path}: missing monster_id")
            continue
        kb[mid] = doc
    return kb


# -------------------------------------------------------------------
# 精确检索
# -------------------------------------------------------------------
def get_monster_doc(kb: Dict[str, dict], monster_id: str) -> Optional[dict]:
    """按 monster_id 精确取文档；找不到则尝试 aliases 匹配。"""
    if monster_id in kb:
        return kb[monster_id]
    target = monster_id.lower().strip()
    for doc in kb.values():
        if doc["monster_id"].lower() == target:
            return doc
        for alias in doc.get("aliases", []):
            if alias.lower() == target:
                return doc
    return None


# -------------------------------------------------------------------
# 给视觉 RAG 的结果做置信度评级
# -------------------------------------------------------------------
def assess_confidence(final_prediction: dict, crop_results: List[dict]) -> str:
    """
    依据视觉模块结果（result.json）输出置信度等级：
    high / medium / low / uncertain

    判定规则（与玩法文档十一章对齐）：
        - 没有 monster_name → uncertain
        - confidence == 'high' 直接 high
        - 'medium' / 'low' 看 Top-1/Top-2 间距：
            如果存在某个 crop 的 (Top-1.score - Top-2.score) >= 0.10
            且其类别 == final_prediction.monster_name → 升 high
        - 其他情况按 final_prediction.confidence 透传
    """
    name = final_prediction.get("monster_name")
    base = final_prediction.get("confidence", "uncertain")
    if not name:
        return "uncertain"

    if base == "high":
        return "high"

    # 看是否有强证据 crop（margin >= 0.10）
    for c in crop_results:
        if c.get("decision") != name:
            continue
        topk = c.get("topk") or []
        if len(topk) < 2:
            continue
        margin = float(topk[0]["score"]) - float(topk[1]["score"])
        if margin >= 0.10:
            return "high"

    return base  # medium / low / uncertain


# -------------------------------------------------------------------
# 主入口：基于视觉 result.json 检索 KB
# -------------------------------------------------------------------
def retrieve_monster_knowledge(
    visual_result: dict,
    kb: Dict[str, dict],
    include_secondary: bool = True,
    secondary_min_votes: float = 0.5,
) -> dict:
    """
    输入：detect_and_retrieve_demo.py 输出的 result.json 内容（dict）
    输出：玩法文档第七章 retrieved_monster_knowledge 结构

    {
      "primary_confidence": "high"|"medium"|"low"|"uncertain",
      "primary_monster_id": "niutouguai" or None,
      "retrieved_monster_knowledge": [ ...doc with visual_reason... ],
      "uncertain_reason": "..." (仅 uncertain 时填)
    }
    """
    final_pred = visual_result.get("final_prediction", {}) or {}
    crop_results = visual_result.get("crop_results", []) or []

    primary_id = final_pred.get("monster_name")
    confidence = assess_confidence(final_pred, crop_results)

    # 视觉证据（来自 GroundingDINO label + 数量 + 置信度）
    visual_reason = _build_visual_reason(final_pred, crop_results)

    out: dict = {
        "primary_confidence": confidence,
        "primary_monster_id": primary_id,
        "retrieved_monster_knowledge": [],
    }

    if confidence == "uncertain" or primary_id is None:
        out["uncertain_reason"] = (
            "视觉模块未能给出可信类别；"
            f"vote_detail={final_pred.get('vote_detail', {})}, "
            f"valid={final_pred.get('valid_count', 0)}, "
            f"uncertain={final_pred.get('uncertain_count', 0)}"
        )
        return out

    # primary 文档
    primary_doc = get_monster_doc(kb, primary_id)
    if primary_doc:
        out["retrieved_monster_knowledge"].append(
            _enrich_doc(primary_doc, confidence, visual_reason,
                        count=final_pred.get("valid_count", 0))
        )

    # secondary 候选（vote_detail 里除 primary 外票数较高的类别）
    if include_secondary:
        votes = final_pred.get("vote_detail", {}) or {}
        secondary_ids = [
            cls for cls, v in votes.items()
            if cls != primary_id and float(v) >= secondary_min_votes
        ]
        for sid in secondary_ids:
            doc = get_monster_doc(kb, sid)
            if doc:
                out["retrieved_monster_knowledge"].append(
                    _enrich_doc(doc, "low",
                                [f"vote_detail 中票数 {round(float(votes[sid]), 4)}"],
                                count=None)
                )

    return out


def _build_visual_reason(final_pred: dict, crop_results: List[dict]) -> List[str]:
    """从视觉结果中拼出 visual_reason 列表。"""
    reasons: List[str] = []
    name = final_pred.get("monster_name")
    if not name:
        return reasons

    valid = final_pred.get("valid_count", 0)
    if valid:
        reasons.append(f"画面中有 {valid} 个 crop 被判定为 {name}")

    # GroundingDINO 给出的 phrase 词
    phrases = []
    for c in crop_results:
        if c.get("decision") == name:
            p = c.get("groundingdino_label")
            if p and p != "(empty)":
                phrases.append(p)
    if phrases:
        unique = list(dict.fromkeys(phrases))  # 保序去重
        reasons.append(f"GroundingDINO 文本特征：{', '.join(unique)}")

    # 最高分 crop 的相似度
    best_score = 0.0
    for c in crop_results:
        if c.get("decision") == name and c.get("topk"):
            best_score = max(best_score, float(c["topk"][0]["score"]))
    if best_score:
        reasons.append(f"DINOv2 视觉相似度最高分：{best_score:.4f}")

    return reasons


def _enrich_doc(doc: dict, confidence: str, visual_reason: List[str],
                count: Optional[int]) -> dict:
    """给文档增加运行时字段（confidence / visual_reason / count）。"""
    out = {
        "monster_id": doc["monster_id"],
        "monster_name": doc.get("monster_name"),
        "monster_type": doc.get("monster_type"),
        "confidence": confidence,
        "visual_reason": visual_reason,
        "combat_features": doc.get("combat_features", []),
        "danger_points": doc.get("danger_points", []),
        "counter_strategy": doc.get("counter_strategy", []),
        "appears_in": doc.get("appears_in", []),
    }
    if count is not None:
        out["count"] = count
    return out
