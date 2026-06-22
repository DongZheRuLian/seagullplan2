"""
端到端：基于视觉模块的 result.json，做怪物知识 RAG 检索，并调用 DeepSeek 生成打法建议。

流程：
    1. 读取 outputs/<demo_xxx>/result.json
    2. 加载 data/monster_kb/ 怪物知识库
    3. 根据 final_prediction + crop_results 检索知识 + 评估置信度
    4. 拼 prompt，调用 DeepSeek
    5. 保存 strategy.json + 终端打印

用法：
    export DEEPSEEK_API_KEY=sk-xxxx
    python generate_strategy.py \
        --result_json outputs/demo_005/result.json \
        --user_question "这波应该怎么打？" \
        --map_name "幽暗密林"
"""

import argparse
import json
import os
import sys

# macOS 上 PyTorch 和 FAISS 都自带 OpenMP，会触发 "OMP: Error #15"，先放行
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from rag.monster_kb import load_monster_kb, retrieve_monster_knowledge
from rag.llm_client import DeepSeekClient, DEFAULT_MODEL


SYSTEM_PROMPT = """你是一个 DNF 手游陪玩助手，正在跟玩家语音/打字唠嗑式地提示打法。

要求：
1. 风格：口语化、像朋友在旁边支招，可以用"哥们""老铁""这波"等用词，不要写得像攻略文章；
2. 长度：总共 1~2 句话，简短直接，能说清就别多说；
3. 内容：必须提到怪物种类 + 一个最关键的打法建议；不要描述怪物数量、不要描述位置坐标、不要分段、不要用编号或列表符号；
4. 关于怪物名：
   - 只要 RAG 检索到了具体怪物（不管 confidence 是 high/medium/low），都直接用肯定语气说"这波是 XXX"，不要用"看着像""疑似""可能是"这种保守措辞；
   - 只有当 primary_confidence == "uncertain" 或 RAG 没检索到任何怪物时，才不要说具体怪名，改成"看不太准是啥怪"再给个通用建议；
5. 不要编造画面里没出现的信息。"""


USER_PROMPT_TEMPLATE = """当前画面检测结果：
{detection_summary}

RAG 检索到的怪物知识：
{retrieved_monster_knowledge}

玩家问题：
{user_question}

请用 1~2 句话口语化回答："""


def build_detection_summary(visual_result: dict, scene_info: dict) -> str:
    """把视觉模块结果压成一段简洁文本，给 LLM 看。"""
    final = visual_result.get("final_prediction", {}) or {}
    crops = visual_result.get("crop_results", []) or []

    lines = []
    lines.append(f"- 图像路径: {visual_result.get('image_path')}")
    size = visual_result.get("image_size", {})
    if size:
        lines.append(f"- 图像尺寸: {size.get('width')}x{size.get('height')}")
    lines.append(f"- 有效检测框数: {visual_result.get('num_valid_boxes', 0)}")

    name = final.get("monster_name")
    conf = final.get("confidence")
    if name:
        lines.append(f"- 主要怪物: {name} (confidence={conf}, "
                     f"valid_count={final.get('valid_count')}, "
                     f"uncertain_count={final.get('uncertain_count')})")
    else:
        lines.append(f"- 主要怪物: (uncertain) "
                     f"valid={final.get('valid_count', 0)}, "
                     f"uncertain={final.get('uncertain_count', 0)}")
    if final.get("vote_detail"):
        lines.append(f"- 投票分布: {final['vote_detail']}")

    # 各 crop 的位置（按图像归一化）
    img_w = (size or {}).get("width")
    img_h = (size or {}).get("height")
    if img_w and img_h and crops:
        positions = []
        for c in crops:
            if c.get("decision") == "uncertain":
                continue
            x1, y1, x2, y2 = c["bbox_xyxy"]
            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            pos_h = "left" if cx < 0.4 else ("right" if cx > 0.6 else "center")
            pos_v = "top" if cy < 0.4 else ("bottom" if cy > 0.6 else "middle")
            positions.append(f"crop_{c['crop_id']}={c['decision']}@{pos_h}-{pos_v}")
        if positions:
            lines.append(f"- 怪物分布: {', '.join(positions)}")

    if scene_info:
        if scene_info.get("map_name"):
            lines.append(f"- 当前地图: {scene_info['map_name']}")
        if scene_info.get("player_position"):
            lines.append(f"- 玩家站位: {scene_info['player_position']}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser("Generate strategy via DeepSeek using monster KB RAG")
    parser.add_argument("--result_json", type=str, required=True,
                        help="视觉模块输出的 result.json 路径")
    parser.add_argument("--kb_dir", type=str, default="data/monster_kb")
    parser.add_argument("--user_question", type=str, default="这波应该怎么打？")
    parser.add_argument("--map_name", type=str, default="",
                        help="可选：当前地图/副本名")
    parser.add_argument("--player_position", type=str, default="",
                        help="可选：玩家站位（left / center / right）")

    # LLM 参数
    parser.add_argument("--api_key", type=str, default=None,
                        help="DeepSeek API key，未提供则读取环境变量 DEEPSEEK_API_KEY")
    parser.add_argument("--base_url", type=str,
                        default="https://api.deepseek.com")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="DeepSeek 模型名，默认 deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_tokens", type=int, default=1024)

    parser.add_argument("--output_path", type=str, default="",
                        help="strategy.json 保存路径，默认 result.json 同目录")
    parser.add_argument("--dry_run", action="store_true",
                        help="只构造 prompt，不调用 LLM")

    args = parser.parse_args()

    # ============================================================
    # 1. 读视觉结果
    # ============================================================
    if not os.path.exists(args.result_json):
        print(f"[err] result_json not found: {args.result_json}", file=sys.stderr)
        sys.exit(1)
    with open(args.result_json, "r", encoding="utf-8") as f:
        visual_result = json.load(f)

    # ============================================================
    # 2. 加载 KB + 检索
    # ============================================================
    kb = load_monster_kb(args.kb_dir)
    print(f"[kb] loaded {len(kb)} monsters: {list(kb.keys())}")

    rag_out = retrieve_monster_knowledge(visual_result, kb)

    print("\n" + "=" * 60)
    print("[RAG retrieved]")
    print("=" * 60)
    print(f"primary_confidence = {rag_out['primary_confidence']}")
    print(f"primary_monster_id = {rag_out['primary_monster_id']}")
    print(f"docs retrieved     = "
          f"{[d['monster_id'] for d in rag_out['retrieved_monster_knowledge']]}")
    if rag_out.get("uncertain_reason"):
        print(f"uncertain_reason   = {rag_out['uncertain_reason']}")

    # ============================================================
    # 3. 构造 prompt
    # ============================================================
    scene_info = {}
    if args.map_name:
        scene_info["map_name"] = args.map_name
    if args.player_position:
        scene_info["player_position"] = args.player_position

    detection_summary = build_detection_summary(visual_result, scene_info)
    retrieved_str = json.dumps(
        rag_out["retrieved_monster_knowledge"],
        ensure_ascii=False, indent=2,
    )
    user_prompt = USER_PROMPT_TEMPLATE.format(
        detection_summary=detection_summary,
        retrieved_monster_knowledge=retrieved_str,
        user_question=args.user_question,
    )

    print("\n" + "=" * 60)
    print("[Prompt to LLM]")
    print("=" * 60)
    print("--- system ---")
    print(SYSTEM_PROMPT)
    print("--- user ---")
    print(user_prompt)

    # ============================================================
    # 4. 调用 DeepSeek
    # ============================================================
    answer = None
    if args.dry_run:
        print("\n[dry_run] 跳过 LLM 调用")
    else:
        print("\n" + "=" * 60)
        print(f"[Calling DeepSeek: {args.model}]")
        print("=" * 60)
        client = DeepSeekClient(
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
        )
        answer = client.chat(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print("\n" + "-" * 60)
        print(answer)
        print("-" * 60)

    # ============================================================
    # 5. 保存
    # ============================================================
    output_path = args.output_path or os.path.join(
        os.path.dirname(os.path.abspath(args.result_json)),
        "strategy.json",
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    out = {
        "result_json": args.result_json,
        "user_question": args.user_question,
        "scene_info": scene_info,
        "rag": rag_out,
        "prompt": {
            "system": SYSTEM_PROMPT,
            "user":   user_prompt,
        },
        "model": args.model,
        "answer": answer,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[done] saved -> {output_path}")


if __name__ == "__main__":
    main()
