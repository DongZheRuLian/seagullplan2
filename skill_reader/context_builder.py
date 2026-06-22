"""
根据 skill_state.json 生成自然语言上下文，供后续大模型/SFT 使用。
"""

from __future__ import annotations

from typing import List


def build_skill_context(skill_states: List[dict]) -> str:
    """
    输出形如：
    "当前技能状态：火球术可用，可作为主要远程输出手段；陨石术冷却中（约17秒），..."
    """
    if not skill_states:
        return "当前没有可读取的技能状态。"

    avail_parts: List[str] = []
    cd_parts: List[str] = []
    default_parts: List[str] = []

    for s in skill_states:
        name = s.get("name") or s.get("slot_id") or "技能"
        status = s.get("status")
        cd = s.get("cooldown_seconds")
        desc = s.get("description") or ""
        # description 可能很长，截取一句
        short_desc = desc.split("，")[0].split("。")[0] if desc else ""

        if status == "available":
            if s.get("confidence") == "default":
                default_parts.append(name)
            else:
                if short_desc:
                    avail_parts.append(f"{name}可用（{short_desc}）")
                else:
                    avail_parts.append(f"{name}可用")
        elif status == "cooldown":
            if isinstance(cd, int):
                if short_desc:
                    cd_parts.append(f"{name}冷却中（约{cd}秒，{short_desc}）")
                else:
                    cd_parts.append(f"{name}冷却中（约{cd}秒）")
            else:
                cd_parts.append(f"{name}冷却中（剩余时间未知）")
        else:  # uncertain 或其他
            cd_parts.append(f"{name}状态未确定")

    segments: List[str] = []
    if avail_parts:
        segments.append("可用技能：" + "；".join(avail_parts))
    if cd_parts:
        segments.append("冷却中：" + "；".join(cd_parts))
    if default_parts:
        segments.append("默认可用：" + "、".join(default_parts))

    return "当前技能状态：" + "。".join(segments) + "。"
