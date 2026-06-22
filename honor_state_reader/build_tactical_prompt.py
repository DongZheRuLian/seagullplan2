"""Build a tactical-analysis prompt from honor_state.json.

This keeps the central model input stable: screenshot state, known heroes,
retrieved hero / item / skill knowledge, and the candidate task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


SYSTEM_PROMPT = (
    "你是一个稳健型王者荣耀战术分析助手。你只能基于截图和外部工具给出的客观观测、"
    "对局英雄信息、英雄/装备/技能知识做判断。不要编造敌方位置、技能状态或视野信息。"
    "如果关键信息缺失，要明确说明并给保守建议。"
)


def compact_state(state: Dict[str, Any], task: str) -> Dict[str, Any]:
    skills = state.get("self_state", {}).get("skills", [])
    important_skills = [
        {
            "slot_id": s.get("slot_id"),
            "name": s.get("name"),
            "status": s.get("status"),
            "cooldown_seconds": s.get("cooldown_seconds"),
            "skill_type": s.get("skill_type", []),
            "usage": s.get("usage", ""),
        }
        for s in skills
    ]
    visual = state.get("visual_objects", {})
    return {
        "task": task,
        "image_path": state.get("image_path"),
        "match_context": state.get("match_context", {}),
        "ui_reading": {
            "game_time": state.get("ui_reading", {}).get("game_time"),
            "score": state.get("ui_reading", {}).get("score"),
            "gold": state.get("ui_reading", {}).get("gold"),
        },
        "self_state": {
            "role": state.get("self_state", {}).get("role"),
            "skills": important_skills,
        },
        "visual_objects": {
            "nearby_ally_count": visual.get("nearby_ally_count"),
            "nearby_enemy_count": visual.get("nearby_enemy_count"),
            "main_view_enemy_count": visual.get("main_view_enemy_count"),
            "main_view_ally_count": visual.get("main_view_ally_count"),
            "objectives": visual.get("objectives", []),
            "objects": visual.get("objects", [])[:20],
        },
        "minimap_observation": state.get("minimap_observation", {}),
        "retrieved_knowledge": state.get("retrieved_knowledge", {}),
        "candidate_actions": state.get("candidate_actions", []),
    }


def build_messages(state: Dict[str, Any], task: str, question: str) -> Dict[str, Any]:
    user = {
        "player_question": question,
        "state": compact_state(state, task),
        "required_output_schema": {
            "key_observations": ["必须引用截图/工具状态中的事实"],
            "risk_analysis": ["说明主要风险和不确定信息"],
            "decision": "英文蛇形短标签",
            "action_plan": ["2-4步可执行建议"],
            "companion_response": "给玩家看的1-2句话口语建议"
        },
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False, indent=2)},
        ]
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build Honor tactical prompt from state JSON")
    p.add_argument("--state_json", type=Path, required=True)
    p.add_argument("--task", default="general_tactical_analysis")
    p.add_argument("--question", default="这波应该怎么处理？")
    p.add_argument("--output_json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    state = json.loads(args.state_json.read_text(encoding="utf-8"))
    messages = build_messages(state, args.task, args.question)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(messages, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
