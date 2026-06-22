"""
DNF 怪物陪玩助手 - 一键端到端入口

输入：一张游戏截图 + 玩家问题
输出：大模型生成的口语化打法建议（终端直接打印）

内部链路（一次跑完）：
    截图
    → GroundingDINO 检测怪物框
    → UI/面积过滤 + class-agnostic NMS
    → 裁剪 crop
    → DINOv2 视觉编码
    → FAISS 检索（怪物视觉图库）
    → 加权投票聚合
    → 怪物知识 KB 检索 + 置信度评估
    → DeepSeek 大模型生成口语化建议
    → 终端输出 + 保存 outputs/<run_name>/{detected.jpg, crops/, result.json, strategy.json}

最简用法：
    export DEEPSEEK_API_KEY=sk-xxxx
    python dnf_assistant.py -i data/005.jpg

完整用法：
    python dnf_assistant.py \
        -i data/005.jpg \
        -q "这波怎么打？" \
        --map_name "幽暗密林" \
        --player_position "left"
"""

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime
from typing import List

# ============================================================
# 静默优先：在导入任何重依赖之前先压掉警告 / 日志
# ============================================================
# 这里必须最早执行，否则下面 import torch/transformers 时还是会刷屏
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
logging.disable(logging.WARNING)  # logging 警告也压掉

# macOS 上 PyTorch 和 FAISS 都自带 OpenMP，会触发 "OMP: Error #15"，先放行
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 把 demo/ 加入 path（要复用 GroundingDINO 的推理函数）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))

# ========== 视觉部分依赖（来自 detect_and_retrieve_demo.py 的相同导入）==========
import numpy as np
from PIL import Image

from inference_on_a_image import (  # noqa: E402  来自 demo/inference_on_a_image.py
    load_image,
    load_model,
    get_grounding_output,
)

from detect_and_retrieve_demo import (  # noqa: E402  复用过滤 / 可视化函数
    filter_boxes,
    draw_detected_image,
)

from rag.visual_rag import (  # noqa: E402
    DinoV2Encoder,
    aggregate_crop_decisions,
    class_agnostic_nms,
    decide_for_crop,
    load_faiss_index,
    load_metadata,
    search_topk_by_class,
    select_device,
)

# ========== 知识库 + LLM 部分 ==========
from rag.monster_kb import load_monster_kb, retrieve_monster_knowledge  # noqa: E402
from rag.llm_client import DeepSeekClient, DEFAULT_MODEL  # noqa: E402

from generate_strategy import (  # noqa: E402  复用 prompt 模板和 summary 拼装
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_detection_summary,
)


def parse_args():
    p = argparse.ArgumentParser(
        "DNF Monster Assistant: detect -> retrieve -> answer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # —— 必填 ——
    p.add_argument("--image_path", "-i", type=str, required=True,
                   help="DNF 游戏截图路径")

    # —— 玩家上下文 ——
    p.add_argument("--user_question", "-q", type=str, default="这波怎么打？")
    p.add_argument("--map_name", type=str, default="")
    p.add_argument("--player_position", type=str, default="")

    # —— GroundingDINO ——
    p.add_argument("--config_file", "-c", type=str,
                   default="groundingdino/config/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--checkpoint_path", "-p", type=str,
                   default="weights/groundingdino_swint_ogc.pth")
    p.add_argument("--text_prompt", "-t", type=str,
                   default=("enemy monster . game enemy . small monster . creature . "
                            "humanoid enemy . beast enemy . insect monster ."))
    p.add_argument("--box_threshold", type=float, default=0.20)
    p.add_argument("--text_threshold", type=float, default=0.25)

    # —— DINOv2 / FAISS ——
    p.add_argument("--model_name", type=str, default="facebook/dinov2-small")
    p.add_argument("--index_path", type=str,
                   default="rag_index_dinov2/monster_visual.index")
    p.add_argument("--metadata_path", type=str,
                   default="rag_index_dinov2/monster_metadata.json")

    # —— 决策 / 过滤 ——
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--accept_score_threshold", type=float, default=0.70)
    p.add_argument("--high_score_margin", type=float, default=0.02)
    p.add_argument("--min_score", type=float, default=0.30)
    p.add_argument("--margin_threshold", type=float, default=0.05)
    p.add_argument("--min_box_area_ratio", type=float, default=0.001)
    p.add_argument("--max_box_area_ratio", type=float, default=0.50)
    p.add_argument("--nms_iou", type=float, default=0.5)

    # —— KB ——
    p.add_argument("--kb_dir", type=str, default="data/monster_kb")

    # —— LLM ——
    p.add_argument("--api_key", type=str, default=None,
                   help="DeepSeek API key（不传则读 DEEPSEEK_API_KEY）")
    p.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    p.add_argument("--llm_model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max_tokens", type=int, default=512)

    # —— 输出 ——
    p.add_argument("--output_dir", "-o", type=str, default="",
                   help="结果保存目录；不传则按时间戳自动生成 outputs/run_xxx/")
    p.add_argument("--cpu-only", action="store_true",
                   help="强制 CPU；不传则自动检测：有 CUDA 用 CUDA，否则 CPU")
    p.add_argument("--no_save", action="store_true",
                   help="只打印，不保存任何中间文件")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="打印所有中间步骤日志（默认静默）")

    args = p.parse_args()

    # 自动检测：没有 CUDA 就强制 cpu_only=True，避免用户每次都要加 --cpu-only
    if not args.cpu_only:
        try:
            import torch
            if not torch.cuda.is_available():
                args.cpu_only = True
        except Exception:
            args.cpu_only = True

    return args


def log(args, msg: str):
    """中间步骤日志：默认静默，仅在 --verbose / -v 时打印。"""
    if getattr(args, "verbose", False):
        print(msg)


def run_visual_pipeline(args, output_dir: str) -> dict:
    """跑完视觉链路，返回 result 字典（结构与 detect_and_retrieve_demo.py 一致）。"""
    # 1. GroundingDINO
    log(args, "[1/4] GroundingDINO detection ...")
    image_pil, image_tensor = load_image(args.image_path)
    W, H = image_pil.size

    model = load_model(args.config_file, args.checkpoint_path,
                       cpu_only=args.cpu_only)
    boxes_filt, pred_phrases = get_grounding_output(
        model, image_tensor, args.text_prompt,
        args.box_threshold, args.text_threshold,
        cpu_only=args.cpu_only, token_spans=None,
    )
    log(args, f"      raw detections: {len(boxes_filt)}")

    # 2. 过滤 + NMS
    log(args, "[2/4] filtering UI/area + NMS ...")
    all_items = filter_boxes(
        boxes_filt, pred_phrases, W, H,
        args.min_box_area_ratio, args.max_box_area_ratio,
    )
    passed = [it for it in all_items if it["filter_reason"] is None]

    valid_items: List[dict] = []
    if passed:
        if args.nms_iou < 1.0:
            xyxy = np.array([it["bbox_xyxy"] for it in passed], dtype=np.float32)
            scores = np.array([it["confidence"] for it in passed], dtype=np.float32)
            keep_idx = class_agnostic_nms(xyxy, scores, iou_threshold=args.nms_iou)
            valid_items = [passed[i] for i in keep_idx]
        else:
            valid_items = passed
    log(args, f"      valid boxes: {len(valid_items)}")

    crops: List[Image.Image] = []
    crop_paths: List[str] = []
    if valid_items:
        crops_dir = os.path.join(output_dir, "crops")
        os.makedirs(crops_dir, exist_ok=True)
        for idx, it in enumerate(valid_items, start=1):
            x1, y1, x2, y2 = it["bbox_xyxy"]
            x1 = max(0, int(x1)); y1 = max(0, int(y1))
            x2 = min(W, int(x2)); y2 = min(H, int(y2))
            crop = image_pil.crop((x1, y1, x2, y2))
            crop_path = os.path.join(crops_dir, f"crop_{idx:03d}.png")
            if not args.no_save:
                crop.save(crop_path)
            crops.append(crop)
            crop_paths.append(crop_path)

    # 3. DINOv2 + FAISS
    log(args, "[3/4] DINOv2 + FAISS retrieval ...")
    crop_results: List[dict] = []
    crop_decisions_for_aggr: List[dict] = []

    if valid_items:
        device = select_device(cpu_only=args.cpu_only)
        encoder = DinoV2Encoder(model_name=args.model_name, device=device)
        index = load_faiss_index(args.index_path)
        metadata = load_metadata(args.metadata_path)
        crop_embeddings = encoder.encode_images(crops)

        for i, (it, crop_path, emb) in enumerate(
                zip(valid_items, crop_paths, crop_embeddings), start=1):
            topk = search_topk_by_class(index, metadata, emb, top_k=args.top_k)
            decision, top1_score = decide_for_crop(
                topk,
                accept_score_threshold=args.accept_score_threshold,
                margin_threshold=args.margin_threshold,
                min_score=args.min_score,
                high_score_margin=args.high_score_margin,
            )
            crop_results.append({
                "crop_id": i,
                "crop_path": crop_path,
                "bbox_xyxy": [round(v, 2) for v in it["bbox_xyxy"]],
                "groundingdino_label": it["label"],
                "groundingdino_score": round(it["confidence"], 4),
                "topk": [
                    {
                        "monster_name": r["monster_name"],
                        "score": round(r["score"], 4),
                        "sample_path": r["sample_path"],
                    } for r in topk
                ],
                "decision": decision,
                "top1_score": round(top1_score, 4),
            })
            crop_decisions_for_aggr.append({"decision": decision, "top1_score": top1_score})

    # 4. 聚合
    final = aggregate_crop_decisions(crop_decisions_for_aggr)
    log(args, f"      final: {final.get('monster_name')} "
              f"(confidence={final.get('confidence')}, "
              f"valid={final.get('valid_count')}, "
              f"uncertain={final.get('uncertain_count')})")

    # 保存可视化与 result.json
    if not args.no_save and valid_items:
        detected_img = draw_detected_image(image_pil, valid_items,
                                           crop_decisions_for_aggr)
        detected_img.convert("RGB").save(
            os.path.join(output_dir, "detected.jpg"), quality=92,
        )

    result = {
        "image_path": args.image_path,
        "image_size": {"width": W, "height": H},
        "num_detected_boxes": len(boxes_filt),
        "num_valid_boxes": len(valid_items),
        "crop_results": crop_results,
        "final_prediction": final,
    }
    if not args.no_save:
        with open(os.path.join(output_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def run_kb_and_llm(args, visual_result: dict, output_dir: str) -> str:
    """KB 检索 + 调 LLM，返回回答字符串。"""
    log(args, "[4/4] KB retrieval + LLM ...")
    kb = load_monster_kb(args.kb_dir)
    rag_out = retrieve_monster_knowledge(visual_result, kb)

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

    client = DeepSeekClient(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.llm_model,
    )
    answer = client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    if not args.no_save:
        with open(os.path.join(output_dir, "strategy.json"), "w", encoding="utf-8") as f:
            json.dump({
                "image_path": args.image_path,
                "user_question": args.user_question,
                "scene_info": scene_info,
                "rag": rag_out,
                "prompt": {"system": SYSTEM_PROMPT, "user": user_prompt},
                "model": args.llm_model,
                "answer": answer,
            }, f, ensure_ascii=False, indent=2)
    return answer


def main():
    args = parse_args()

    if not os.path.exists(args.image_path):
        print(f"[err] image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    # 决定输出目录
    if args.no_save:
        output_dir = ""
    else:
        if args.output_dir:
            output_dir = args.output_dir
        else:
            stem = os.path.splitext(os.path.basename(args.image_path))[0]
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join("outputs", f"run_{stem}_{ts}")
        os.makedirs(output_dir, exist_ok=True)

    t0 = time.time()
    visual_result = run_visual_pipeline(args, output_dir)
    t1 = time.time()
    answer = run_kb_and_llm(args, visual_result, output_dir)
    t2 = time.time()

    # —— 最终输出 ——
    print()
    print("=" * 60)
    print("【DNF 陪玩助手】")
    print("=" * 60)
    if visual_result["final_prediction"].get("monster_name"):
        print(f"识别结果: {visual_result['final_prediction']['monster_name']} "
              f"(confidence={visual_result['final_prediction']['confidence']})")
    else:
        print("识别结果: uncertain")
    print(f"玩家问题: {args.user_question}")
    print("-" * 60)
    print(answer)
    print("-" * 60)
    if getattr(args, "verbose", False):
        print(f"耗时: 视觉 {t1 - t0:.1f}s + LLM {t2 - t1:.1f}s = "
              f"总 {t2 - t0:.1f}s")
        if output_dir:
            print(f"结果保存: {output_dir}/")


if __name__ == "__main__":
    main()
