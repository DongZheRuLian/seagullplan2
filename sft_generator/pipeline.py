"""
DNF 多模态 SFT 数据生成主管线。

端到端流程：
    读取截图 → GroundingDINO 识别怪物 → 读取技能冷却 → RAG 检索 → 构造 prompt
    → 调用 deepseek-v4-pro 生成样本 → 质量检查 → 输出训练数据

输出：
    1. data/dnf-JSON/dnf_sft_20.json      — 最终训练 JSON（所有样本汇总）
    2. data/dnf-JSON/dnf_sft_20.jsonl     — 最终训练 JSONL（每行一条）
    3. data/dnf-JSON/debug_intermediate.json — 调试中间信息

用法：
    export DEEPSEEK_API_KEY="你的密钥"
    python -m sft_generator.pipeline \
        --image_dir data/dnf-PIC \
        --num_images 20 \
        --output_dir data/dnf-JSON
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Set

# 压制不相关警告
warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
logging.disable(logging.WARNING)

# 把项目根目录和 demo/ 加入 path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "demo"))

from sft_generator.question_bank import select_questions
from sft_generator.rag_retriever import (
    format_docs_for_prompt,
    load_rule_docs,
    retrieve_docs,
)
from sft_generator.prompt_builder import SYSTEM_PROMPT, build_user_prompt
from sft_generator.quality_checker import check_all_samples


def parse_args():
    p = argparse.ArgumentParser("DNF SFT Data Generation Pipeline")

    # 输入/输出
    p.add_argument("--image_dir", default="data/dnf-PIC",
                   help="游戏截图目录")
    p.add_argument("--num_images", type=int, default=20,
                   help="处理前 N 张图片")
    p.add_argument("--output_dir", default="data/dnf-JSON",
                   help="输出目录")
    p.add_argument("--rule_dir", default="data/dnf-RUL",
                   help="玩法知识文档目录")

    # 怪物检测
    p.add_argument("--config_file", default="groundingdino/config/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--checkpoint_path", default="weights/groundingdino_swint_ogc.pth")
    p.add_argument("--text_prompt", default=(
        "enemy monster . game enemy . small monster . creature . "
        "humanoid enemy . beast enemy . insect monster ."))
    p.add_argument("--box_threshold", type=float, default=0.20)
    p.add_argument("--text_threshold", type=float, default=0.25)

    # DINOv2 / FAISS
    p.add_argument("--model_name", default="facebook/dinov2-small")
    p.add_argument("--index_path", default="rag_index_dinov2/monster_visual.index")
    p.add_argument("--metadata_path", default="rag_index_dinov2/monster_metadata.json")

    # 技能读取
    p.add_argument("--skill_config", default="data/skill/skill.json")

    # LLM
    p.add_argument("--llm_model", default="deepseek-v4-pro")
    p.add_argument("--base_url", default="https://api.deepseek.com")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=2048)

    # 运行模式
    p.add_argument("--cpu-only", action="store_true", default=True)
    p.add_argument("--verbose", "-v", action="store_true")

    return p.parse_args()


# ============================================================
# 怪物检测（复用 detect_and_retrieve_demo.py 的逻辑）
# ============================================================
_CACHED_MODELS = {}


def _get_models(args):
    """预加载模型并缓存，避免每张图重复加载。"""
    if not _CACHED_MODELS:
        from inference_on_a_image import load_model
        from rag.visual_rag import (
            DinoV2Encoder, load_faiss_index, load_metadata, select_device,
        )
        print("  [模型加载] GroundingDINO + DINOv2 + FAISS ...")
        _CACHED_MODELS["dino_model"] = load_model(
            args.config_file, args.checkpoint_path, cpu_only=args.cpu_only)
        device = select_device(cpu_only=args.cpu_only)
        _CACHED_MODELS["encoder"] = DinoV2Encoder(model_name=args.model_name, device=device)
        _CACHED_MODELS["index"] = load_faiss_index(args.index_path)
        _CACHED_MODELS["metadata"] = load_metadata(args.metadata_path)
        print("  [模型加载] 完成")
    return _CACHED_MODELS


def run_monster_detection(image_path: str, args) -> dict:
    """调用 GroundingDINO + DINOv2 + FAISS 检测怪物。"""
    import numpy as np
    import torch
    from PIL import Image

    from inference_on_a_image import load_image, get_grounding_output
    from detect_and_retrieve_demo import filter_boxes
    from rag.visual_rag import (
        aggregate_crop_decisions, class_agnostic_nms,
        decide_for_crop, search_topk_by_class,
    )

    models = _get_models(args)
    dino_model = models["dino_model"]
    encoder = models["encoder"]
    index = models["index"]
    metadata = models["metadata"]

    image_pil, image_tensor = load_image(image_path)
    W, H = image_pil.size

    boxes_filt, pred_phrases = get_grounding_output(
        dino_model, image_tensor, args.text_prompt,
        args.box_threshold, args.text_threshold,
        cpu_only=args.cpu_only, token_spans=None,
    )

    all_items = filter_boxes(boxes_filt, pred_phrases, W, H, 0.001, 0.50)
    passed = [it for it in all_items if it["filter_reason"] is None]

    valid_items = []
    if passed:
        xyxy = np.array([it["bbox_xyxy"] for it in passed], dtype=np.float32)
        scores = np.array([it["confidence"] for it in passed], dtype=np.float32)
        keep_idx = class_agnostic_nms(xyxy, scores, iou_threshold=0.5)
        valid_items = [passed[i] for i in keep_idx]

    if not valid_items:
        return {
            "image_path": image_path,
            "image_size": {"width": W, "height": H},
            "num_valid_boxes": 0,
            "crop_results": [],
            "final_prediction": {
                "monster_name": None, "confidence": "uncertain",
                "valid_count": 0, "uncertain_count": 0, "vote_detail": {},
            },
        }

    crops = []
    for it in valid_items:
        x1, y1, x2, y2 = it["bbox_xyxy"]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(W, int(x2)), min(H, int(y2))
        crops.append(image_pil.crop((x1, y1, x2, y2)))

    crop_embeddings = encoder.encode_images(crops)
    crop_results = []
    crop_decisions = []

    for i, (it, emb) in enumerate(zip(valid_items, crop_embeddings), start=1):
        topk = search_topk_by_class(index, metadata, emb, top_k=3)
        decision, top1_score = decide_for_crop(topk)
        crop_results.append({
            "crop_id": i,
            "bbox_xyxy": [round(v, 2) for v in it["bbox_xyxy"]],
            "decision": decision,
            "top1_score": round(top1_score, 4),
        })
        crop_decisions.append({"decision": decision, "top1_score": top1_score})

    final = aggregate_crop_decisions(crop_decisions)
    return {
        "image_path": image_path,
        "image_size": {"width": W, "height": H},
        "num_valid_boxes": len(valid_items),
        "crop_results": crop_results,
        "final_prediction": final,
    }


# ============================================================
# 技能读取
# ============================================================
def run_skill_reading(image_path: str, skill_config_path: str) -> dict:
    """读取技能状态。返回 {技能名: {status, cooldown_seconds, role}, ...}"""
    import cv2
    from skill_reader.roi_utils import load_skill_config, maybe_rescale_rois, crop_roi
    from skill_reader.ocr_engine import ocr_number

    img = cv2.imread(image_path)
    if img is None:
        return {}
    H, W = img.shape[:2]

    cfg = load_skill_config(skill_config_path)
    cfg, _ = maybe_rescale_rois(cfg, W, H)

    result = {}
    for s in cfg["skills"]:
        name = s.get("name", s["slot_id"])
        cd_read = bool(s.get("cooldown_reading", True))

        if not cd_read:
            result[name] = {
                "status": "available",
                "cooldown_seconds": 0,
                "role": s.get("description", "")[:50],
            }
            continue

        button_crop = crop_roi(img, s["button_roi"])
        ocr_raw, ocr_clean, ocr_int = ocr_number(button_crop, upper_limit=60)

        if ocr_int is not None:
            result[name] = {"status": "cooldown", "cooldown_seconds": ocr_int,
                            "role": s.get("description", "")[:50]}
        else:
            result[name] = {"status": "available", "cooldown_seconds": 0,
                            "role": s.get("description", "")[:50]}

    return result


# ============================================================
# 构建中间状态
# ============================================================
def build_monster_state(visual_result: dict) -> dict:
    """
    从 visual_result 构建 monster_state 中间格式。

    策略：
    - 如果识别到怪物（任何置信度）→ 输出怪物名称
    - 如果完全识别失败 → 取 top1 分数最高的 crop 强行给出怪物名称（标注为"推测"）
    - 如果连 crop 都没有 → 标记 mode="skill_focus"，让模型聚焦技能/生命值建议
    """
    from rag.monster_kb import load_monster_kb, get_monster_doc

    final = visual_result.get("final_prediction", {})
    crop_results = visual_result.get("crop_results", [])

    kb = {}
    kb_dir = "data/monster_kb"
    if os.path.isdir(kb_dir):
        kb = load_monster_kb(kb_dir)

    main_monsters = []
    monster_name = final.get("monster_name")
    mode = "normal"  # normal / inferred / skill_focus

    if monster_name:
        # 正常识别到怪物
        doc = get_monster_doc(kb, monster_name) if kb else None
        entry = {
            "monster_id": monster_name,
            "monster_name": doc.get("monster_name", monster_name) if doc else monster_name,
            "monster_type": doc.get("monster_type", "") if doc else "",
            "count": final.get("valid_count", 1),
            "confidence": final.get("confidence", "low"),
            "effects": doc.get("combat_features", [])[:2] if doc else [],
        }
        main_monsters.append(entry)
    else:
        # 识别失败：尝试从 crop_results 里取分数最高的 top1 强行推断
        best_score = 0.0
        best_name = None
        for c in crop_results:
            if c.get("top1_score", 0) > best_score:
                best_score = c["top1_score"]
                # 从 topk 里取名字（如果有的话）
                topk = c.get("topk", [])
                if topk:
                    best_name = topk[0]["monster_name"]
                elif c.get("decision") and c["decision"] != "uncertain":
                    best_name = c["decision"]

        if best_name and best_score > 0.2:
            # 强行推断：有一定依据但置信度不够的情况
            mode = "inferred"
            doc = get_monster_doc(kb, best_name) if kb else None
            entry = {
                "monster_id": best_name,
                "monster_name": doc.get("monster_name", best_name) if doc else best_name,
                "monster_type": doc.get("monster_type", "") if doc else "",
                "count": 1,
                "confidence": "inferred",
                "effects": doc.get("combat_features", [])[:2] if doc else [],
            }
            main_monsters.append(entry)
        else:
            # 完全无法推断 → 聚焦技能和生命值
            mode = "skill_focus"

    # 位置估计
    img_w = visual_result.get("image_size", {}).get("width", 1)
    if crop_results:
        centers_x = [(c["bbox_xyxy"][0] + c["bbox_xyxy"][2]) / 2 / img_w
                     for c in crop_results if c.get("decision") != "uncertain"]
        if centers_x:
            avg_x = sum(centers_x) / len(centers_x)
            pos = "画面左侧" if avg_x < 0.35 else ("画面右侧" if avg_x > 0.65 else "画面中央")
            if main_monsters:
                main_monsters[0]["position"] = pos

    # 构建 summary
    if mode == "normal":
        m = main_monsters[0]
        summary = f"{m.get('position', '画面中')}存在{m['monster_name']}"
        if m.get("monster_type"):
            summary += f"（{m['monster_type']}）"
    elif mode == "inferred":
        m = main_monsters[0]
        summary = f"画面中疑似存在{m['monster_name']}"
        if m.get("monster_type"):
            summary += f"（{m['monster_type']}）"
        summary += "，可按该怪物机制处理"
    else:
        # skill_focus：不提怪物，让回答聚焦技能和生命值
        summary = "画面中有敌人正在战斗，请根据当前技能状态和生命值给出建议。"

    return {"main_monsters": main_monsters, "summary": summary, "mode": mode}


# ============================================================
# 调用 LLM
# ============================================================
def call_llm(system_prompt: str, user_prompt: str, model: str,
             base_url: str, temperature: float, max_tokens: int) -> str:
    """调用 DeepSeek V4-Pro，API Key 从环境变量读取。"""
    from openai import OpenAI

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "请设置环境变量 DEEPSEEK_API_KEY\n"
            "  export DEEPSEEK_API_KEY=\"你的密钥\""
        )

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
    )
    return resp.choices[0].message.content or ""


def parse_llm_response(raw: str) -> List[dict]:
    """解析 V4-Pro 返回的 JSON 数组。"""
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0]
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0]
    raw = raw.strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return []


# ============================================================
# 质量检查
# ============================================================
def check_sample(sample: dict, skill_state: dict, monster_state: dict) -> dict:
    """对单条样本做自动质量检查。"""
    warnings_list = []
    answer = sample.get("answer", "")
    question = sample.get("question", "")

    # 1. 结构检查
    if not answer:
        warnings_list.append("answer_empty")
    if not question:
        warnings_list.append("question_empty")
    if "观察" not in answer:
        warnings_list.append("missing_observation")
    if "判断" not in answer:
        warnings_list.append("missing_judgment")
    if "建议" not in answer:
        warnings_list.append("missing_suggestion")

    # 2. 不应建议使用冷却中的技能
    cd_skills = [name for name, s in skill_state.items() if s.get("status") == "cooldown"]
    suggestion_part = answer.split("建议")[-1] if "建议" in answer else ""
    for skill_name in cd_skills:
        if f"用{skill_name}" in suggestion_part or f"释放{skill_name}" in suggestion_part:
            warnings_list.append(f"suggests_cooldown_skill:{skill_name}")

    # 3. 怪物为空时不应强行说出具体怪名
    if not monster_state.get("main_monsters"):
        specific_names = {"火焰怪", "冰晶怪", "哥布林", "牛头怪", "猫妖", "杀虫"}
        for name in specific_names:
            if name in answer and "疑似" not in answer and "可能" not in answer:
                warnings_list.append(f"names_undetected_monster:{name}")

    # 4. 低置信度时应有不确定表达
    monsters = monster_state.get("main_monsters", [])
    if monsters and monsters[0].get("confidence") in ("low", "uncertain"):
        uncertain_phrases = ["疑似", "可能", "更像", "可以按", "不确定", "未能明确"]
        if not any(p in answer for p in uncertain_phrases):
            warnings_list.append("low_confidence_but_no_uncertain_expression")

    # 5. 回答太短
    if len(answer) < 40:
        warnings_list.append("answer_too_short")

    # 6. 回答太泛
    generic = ["释放技能攻击敌人", "使用技能打怪", "用技能消灭敌人"]
    if any(g in answer for g in generic):
        warnings_list.append("answer_too_generic")

    # 7. 回答中出现"识别失败"类表达（绝对禁止）
    forbidden = ["识别失败", "无法识别", "未能识别", "工具无法", "检测失败",
                 "未能明确识别", "怪物信息不确定"]
    if any(f in answer for f in forbidden):
        warnings_list.append("answer_mentions_recognition_failure")

    return {"passed": len(warnings_list) == 0, "warnings": warnings_list}


# ============================================================
# 转换为最终训练格式
# ============================================================
def to_training_format(
    image_path: str,
    image_stem: str,
    sample: dict,
) -> dict:
    """
    将 V4-Pro 输出的原始 sample 转换为最终训练格式：
    {id, image, question_type, messages: [{role, content}, ...]}
    """
    question_type = sample.get("question_type", "unknown")
    question = sample.get("question", "")
    answer = sample.get("answer", "")

    return {
        "id": f"{image_stem}_{question_type}",
        "image": image_path,
        "question_type": question_type,
        "messages": [
            {"role": "user", "content": f"<image>\n{question}"},
            {"role": "assistant", "content": answer},
        ],
    }


def to_jsonl_format(image_path: str, image_stem: str, sample: dict) -> dict:
    """转换为 JSONL 行格式。"""
    return {
        "id": f"{image_stem}_{sample.get('question_type', 'unknown')}",
        "image": image_path,
        "question_type": sample.get("question_type", ""),
        "question": sample.get("question", ""),
        "answer": sample.get("answer", ""),
    }


# ============================================================
# 处理单张图片
# ============================================================
def process_single_image(
    image_path: str,
    image_idx: int,
    args,
    rule_docs: List[dict],
) -> dict:
    """
    处理单张图片，返回：
    {
        "image_path": ...,
        "monster_state": ...,
        "skill_state": ...,
        "retrieved_docs": [...],
        "selected_questions": [...],
        "raw_model_output": "...",
        "samples": [...],      # V4-Pro 生成的原始样本
        "auto_check": {...},   # 整体质量
    }
    """
    filename = os.path.basename(image_path)
    print(f"\n{'='*60}")
    print(f"[{image_idx:03d}] {filename}")
    print(f"{'='*60}")

    # 1. 怪物检测
    print("  [1/5] 怪物检测 ...")
    try:
        visual_result = run_monster_detection(image_path, args)
        mn = visual_result["final_prediction"].get("monster_name")
        conf = visual_result["final_prediction"].get("confidence")
        print(f"        结果: {mn or '(uncertain)'} ({conf})")
    except Exception as e:
        print(f"        [err] {e}")
        visual_result = {
            "image_path": image_path, "image_size": {},
            "num_valid_boxes": 0, "crop_results": [],
            "final_prediction": {"monster_name": None, "confidence": "uncertain",
                                  "valid_count": 0, "uncertain_count": 0, "vote_detail": {}},
        }

    # 2. 技能读取
    print("  [2/6] 技能读取 ...")
    try:
        skill_state = run_skill_reading(image_path, args.skill_config)
        cd_count = sum(1 for v in skill_state.values() if v["status"] == "cooldown")
        print(f"        {len(skill_state)} 个技能, {cd_count} 个冷却中")
    except Exception as e:
        print(f"        [err] {e}")
        skill_state = {}

    # 3. 玩家状态（HP/MP）
    print("  [3/6] 玩家状态 ...")
    try:
        from player_state_reader.read_player_state import read_player_state
        player_state = read_player_state(image_path, "data/player/player_config.json")
        hp_st = player_state.get("hp", {}).get("state", "?")
        mp_st = player_state.get("mp", {}).get("state", "?")
        print(f"        HP={hp_st} MP={mp_st}")
    except Exception as e:
        print(f"        [err] {e}")
        player_state = {"hp": {}, "mp": {}, "summary": ""}

    # 4. 构建中间状态
    monster_state = build_monster_state(visual_result)

    # 5. RAG 检索
    monster_names = [m["monster_name"] for m in monster_state.get("main_monsters", [])]
    retrieved = retrieve_docs(monster_names, skill_state, rule_docs, top_k=4)
    retrieved_text = format_docs_for_prompt(retrieved)
    print(f"  [4/6] RAG 召回 {len(retrieved)} 篇文档")

    # 6. 选择问题 + 构建 prompt
    questions = select_questions(n=4)
    user_prompt = build_user_prompt(
        image_path=image_path,
        monster_state=monster_state,
        skill_state=skill_state,
        player_state=player_state,
        retrieved_docs_text=retrieved_text,
        selected_questions=questions,
    )

    # 7. 调用 V4-Pro
    print(f"  [5/6] 调用 {args.llm_model} ...")
    raw_output = ""
    samples = []
    try:
        raw_output = call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=args.llm_model,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        samples = parse_llm_response(raw_output)
        print(f"        生成 {len(samples)} 条样本")
    except Exception as e:
        print(f"        [err] LLM 调用失败: {e}")

    # 8. 质量检查
    print("  [6/6] 质量检查 ...")
    sample_checks = []
    for s in samples:
        chk = check_sample(s, skill_state, monster_state)
        s["auto_check"] = chk
        sample_checks.append(chk)

    passed_count = sum(1 for c in sample_checks if c["passed"])
    total_warnings = [w for c in sample_checks for w in c.get("warnings", [])]
    print(f"        {passed_count}/{len(samples)} 通过, "
          f"{len(total_warnings)} 条 warning")

    return {
        "image_path": image_path,
        "monster_state": monster_state,
        "skill_state": skill_state,
        "player_state": player_state,
        "retrieved_docs": [{"doc_id": d.get("doc_id", ""), "title": d.get("title", "")}
                           for d in retrieved],
        "selected_questions": [{"question_type": q["question_type"], "question": q["question"]}
                               for q in questions],
        "raw_model_output": raw_output,
        "samples": samples,
        "auto_check": {
            "total": len(samples),
            "passed": passed_count,
            "warnings": total_warnings,
        },
    }


# ============================================================
# 主入口
# ============================================================
def main():
    args = parse_args()

    # 检查 API Key
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("[err] 请先设置环境变量 DEEPSEEK_API_KEY：")
        print("  export DEEPSEEK_API_KEY=\"你的密钥\"")
        sys.exit(1)

    # 收集图片
    all_images = sorted([
        f for f in os.listdir(args.image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    images_to_process = all_images[:args.num_images]
    print(f"待处理: {len(images_to_process)} 张图片")
    print(f"模型: {args.llm_model}")
    print(f"输出目录: {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载 RAG 文档
    rule_docs = load_rule_docs(args.rule_dir)
    print(f"规则文档: {len(rule_docs)} 篇\n")

    # 逐张处理
    all_debug = []            # debug_intermediate.json 内容
    all_training = []         # dnf_sft_20.json 内容
    all_jsonl_lines = []      # dnf_sft_20.jsonl 内容

    for idx, filename in enumerate(images_to_process, start=1):
        image_path = os.path.join(args.image_dir, filename)
        image_stem = os.path.splitext(filename)[0]  # e.g. "pic001"

        result = process_single_image(
            image_path=image_path,
            image_idx=idx,
            args=args,
            rule_docs=rule_docs,
        )

        # 收集 debug 信息
        all_debug.append(result)

        # 转换为训练格式
        for sample in result.get("samples", []):
            train_item = to_training_format(image_path, image_stem, sample)
            all_training.append(train_item)

            jsonl_item = to_jsonl_format(image_path, image_stem, sample)
            all_jsonl_lines.append(jsonl_item)

    # ============================================================
    # 保存输出文件
    # ============================================================

    # 1. 最终训练 JSON
    n = len(images_to_process)
    train_json_path = os.path.join(args.output_dir, f"dnf_sft_{n}.json")
    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(all_training, f, ensure_ascii=False, indent=2)

    # 2. 最终训练 JSONL
    train_jsonl_path = os.path.join(args.output_dir, f"dnf_sft_{n}.jsonl")
    with open(train_jsonl_path, "w", encoding="utf-8") as f:
        for line in all_jsonl_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    # 3. 调试中间信息
    debug_path = os.path.join(args.output_dir, "debug_intermediate.json")
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(all_debug, f, ensure_ascii=False, indent=2)

    # ============================================================
    # 打印总结
    # ============================================================
    total_samples = len(all_training)
    total_passed = sum(
        1 for r in all_debug
        for s in r.get("samples", [])
        if s.get("auto_check", {}).get("passed", False)
    )

    print("\n" + "=" * 60)
    print("【生成完成】")
    print("=" * 60)
    print(f"  处理图片: {len(images_to_process)} 张")
    print(f"  生成样本: {total_samples} 条")
    print(f"  质量通过: {total_passed}/{total_samples} "
          f"({total_passed/total_samples*100:.1f}%)" if total_samples else "")
    print(f"\n  训练 JSON:  {train_json_path}")
    print(f"  训练 JSONL: {train_jsonl_path}")
    print(f"  调试信息:   {debug_path}")


if __name__ == "__main__":
    main()
