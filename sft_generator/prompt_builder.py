"""
V4-Pro Prompt 构建器。
"""

from __future__ import annotations

import json
from typing import List


SYSTEM_PROMPT = """你是 DNF 手游的陪玩语音助手，正在实时给玩家支招。
现在给你一张真实游戏截图，以及由工具识别得到的怪物状态、技能冷却状态、玩家生命值/蓝量和 RAG 召回的玩法知识。
你的任务是：基于这张截图和给定事实，为该图片生成 4 条多模态训练样本。

重要要求：
1. 每条样本都是"图片 + 问题 → 回答"。
2. 每条回答必须包含短过程监督，结构固定为：
   观察：说明当前画面、怪物、技能或血量状态中的关键事实；
   判断：基于观察给出局势判断；
   建议：给出具体可执行操作。
3. 风格要求——像朋友在旁边语音连麦支招：
   - 可以用"哥们""老铁""这波""稳一手""别莽""冲就完事"等口语化表达；
   - 简短直接，1~3 句话说清楚，不要写长篇攻略；
   - 不要用编号列表、不要分段、不要像百科文章；
   - 语气自然随意，但建议必须准确可执行。
4. 不要编造图片、工具结果和 RAG 知识都不支持的信息。
5. 不要建议使用仍在冷却中的技能。
6. 绝对不要在回答中出现"识别失败""无法识别""未能识别""工具无法判断"等表达。你生成的是训练数据，模型不应该学到这类回答。
7. 如果怪物识别置信度为 inferred（推测），用"这波看着像""大概率是"等自然口语表达，不要说"疑似"这种书面词。
8. 如果怪物信息不明确（mode=skill_focus），则完全聚焦于技能冷却、生命值、蓝量状态来给建议，自然地说"前面这群怪"或"这波敌人"，然后基于技能和血量给出操作建议。
9. 必须结合玩家当前血量和蓝量：
   - 血量低/极低时建议必须更保守（拉远、保命、等药）；
   - 蓝量低时不要建议连续释放多个高消耗技能；
   - 血量充足+技能全好时可以更积极。
10. 每条回答都必须结合当前截图中的具体状态信息，不能泛泛地说"释放技能攻击敌人"。
11. 输出 JSON 数组，每个元素包含：
    image_path, question_type, question, answer, used_facts, quality_check。

回答风格示例（注意口吻）：
{
  "answer": "观察：右边一群火焰怪在喷，陨石术还得等会儿，血量也就三成出头。\\n判断：这波不能莽，硬冲进去挨两下可能就得躺。\\n建议：先往后拉一拉，火球术远程戳着，留好闪避别乱用，等陨石术好了或者药水转了再往前推。"
}

请只输出 JSON 数组，不要输出额外解释。"""


USER_PROMPT_TEMPLATE = """下面是当前图片的信息：

【图片路径】
{image_path}

【怪物识别结果】
{monster_state}

【技能与药水状态】
{skill_state}

【玩家生命值/蓝量】
{player_state}

【RAG召回玩法知识】
{retrieved_docs}

【本次需要生成的问题】
{selected_questions}

请只输出 JSON 数组，不要输出额外解释。"""


def build_user_prompt(
    image_path: str,
    monster_state: dict,
    skill_state: dict,
    player_state: dict,
    retrieved_docs_text: str,
    selected_questions: List[dict],
) -> str:
    """构造发给 V4-Pro 的 user prompt。"""
    qs = [{"question_type": q["question_type"], "question": q["question"]}
          for q in selected_questions]

    # player_state 用 summary 就够了，简洁
    player_text = player_state.get("summary", "")
    if not player_text:
        player_text = json.dumps(player_state, ensure_ascii=False, indent=2)

    return USER_PROMPT_TEMPLATE.format(
        image_path=image_path,
        monster_state=json.dumps(monster_state, ensure_ascii=False, indent=2),
        skill_state=json.dumps(skill_state, ensure_ascii=False, indent=2),
        player_state=player_text,
        retrieved_docs=retrieved_docs_text,
        selected_questions=json.dumps(qs, ensure_ascii=False, indent=2),
    )
