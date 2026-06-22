"""
批量提取 dnf-PIC 中每张图片的怪物识别 + 技能冷却状态，
将结果保存为一个汇总 JSON 文件。

用法：
    python extract_image_info.py \
        --image_dir data/dnf-PIC \
        --output_dir data/dnf-inf \
        --num_images 0

    # num_images=0 表示处理全部图片，指定数字则处理前 N 张
"""

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import logging
logging.disable(logging.WARNING)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "demo"))


def parse_args():
    p = argparse.ArgumentParser("Extract monster + skill info from DNF screenshots")
    p.add_argument("--image_dir", default="data/dnf-PIC")
    p.add_argument("--output_dir", default="data/dnf-inf")
    p.add_argument("--num_images", type=int, default=0,
                   help="处理前 N 张，0=全部")

    # GroundingDINO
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
    p.add_argument("--player_config", default="data/player/player_config.json")

    p.add_argument("--cpu-only", action="store_true", default=True)
    return p.parse_args()


def detect_monsters(image_path, args, model, encoder, index, metadata):
    """对单张图片做怪物检测，返回结果 dict。"""
    import numpy as np
    import torch
    from PIL import Image

    from inference_on_a_image import load_image, get_grounding_output
    from detect_and_retrieve_demo import filter_boxes
    from rag.visual_rag import (
        aggregate_crop_decisions, class_agnostic_nms,
        decide_for_crop, search_topk_by_class,
    )

    image_pil, image_tensor = load_image(image_path)
    W, H = image_pil.size

    boxes_filt, pred_phrases = get_grounding_output(
        model, image_tensor, args.text_prompt,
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
            "num_valid_boxes": 0,
            "crop_results": [],
            "final_prediction": {
                "monster_name": None, "confidence": "uncertain",
                "valid_count": 0, "uncertain_count": 0, "vote_detail": {},
            },
        }

    # DINOv2 + FAISS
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
            "groundingdino_label": it["label"],
            "groundingdino_score": round(it["confidence"], 4),
            "topk": [{"monster_name": r["monster_name"], "score": round(r["score"], 4)}
                     for r in topk],
            "decision": decision,
            "top1_score": round(top1_score, 4),
        })
        crop_decisions.append({"decision": decision, "top1_score": top1_score})

    final = aggregate_crop_decisions(crop_decisions)

    return {
        "num_valid_boxes": len(valid_items),
        "crop_results": crop_results,
        "final_prediction": final,
    }


def read_skills(image_path, skill_config_path):
    """读取技能冷却状态。"""
    import cv2
    from skill_reader.roi_utils import load_skill_config, maybe_rescale_rois, crop_roi
    from skill_reader.ocr_engine import ocr_number

    img = cv2.imread(image_path)
    if img is None:
        return {}
    H, W = img.shape[:2]

    cfg = load_skill_config(skill_config_path)
    cfg, scale_info = maybe_rescale_rois(cfg, W, H)

    result = {}
    for s in cfg["skills"]:
        name = s.get("name", s["slot_id"])
        cd_read = bool(s.get("cooldown_reading", True))

        if not cd_read:
            result[name] = {"status": "available", "cooldown_seconds": 0}
            continue

        button_crop = crop_roi(img, s["button_roi"])
        _, _, ocr_int = ocr_number(button_crop, upper_limit=60)

        if ocr_int is not None:
            result[name] = {"status": "cooldown", "cooldown_seconds": ocr_int}
        else:
            result[name] = {"status": "available", "cooldown_seconds": 0}

    return result


def main():
    args = parse_args()

    # 收集图片
    all_images = sorted([
        f for f in os.listdir(args.image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    if args.num_images > 0:
        all_images = all_images[:args.num_images]

    print(f"待处理图片: {len(all_images)} 张")
    print(f"输出目录: {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 预加载模型（只加载一次，避免每张图重复加载）
    print("\n[加载模型] GroundingDINO ...")
    from inference_on_a_image import load_model
    from rag.visual_rag import (
        DinoV2Encoder, load_faiss_index, load_metadata, select_device,
    )

    dino_model = load_model(args.config_file, args.checkpoint_path, cpu_only=args.cpu_only)

    print("[加载模型] DINOv2 + FAISS ...")
    device = select_device(cpu_only=args.cpu_only)
    encoder = DinoV2Encoder(model_name=args.model_name, device=device)
    index = load_faiss_index(args.index_path)
    metadata = load_metadata(args.metadata_path)

    print("[加载完成]\n")

    # 逐张处理
    results = []
    t_start = time.time()

    for i, filename in enumerate(all_images, start=1):
        image_path = os.path.join(args.image_dir, filename)
        print(f"[{i:03d}/{len(all_images)}] {filename} ... ", end="", flush=True)

        t0 = time.time()

        # 怪物检测
        try:
            monster_info = detect_monsters(
                image_path, args, dino_model, encoder, index, metadata)
        except Exception as e:
            print(f"怪物检测失败: {e}")
            monster_info = {
                "num_valid_boxes": 0, "crop_results": [],
                "final_prediction": {"monster_name": None, "confidence": "uncertain",
                                     "valid_count": 0, "uncertain_count": 0, "vote_detail": {}},
            }

        # 技能读取
        try:
            skill_info = read_skills(image_path, args.skill_config)
        except Exception as e:
            print(f"技能读取失败: {e}")
            skill_info = {}

        # 玩家状态
        try:
            from player_state_reader.read_player_state import read_player_state
            player_info = read_player_state(image_path, args.player_config)
        except Exception as e:
            print(f"玩家状态读取失败: {e}")
            player_info = {}

        t1 = time.time()

        # 汇总
        image_id = os.path.splitext(filename)[0]  # e.g. "pic000"
        entry = {
            "image_id": image_id,
            "image": filename,
            "image_path": image_path,
            "monster": monster_info,
            "skill": skill_info,
            "player_state": player_info,
        }
        results.append(entry)

        # 打印摘要
        mn = monster_info["final_prediction"].get("monster_name") or "uncertain"
        conf = monster_info["final_prediction"].get("confidence", "")
        cd_count = sum(1 for v in skill_info.values() if v["status"] == "cooldown")
        hp_st = player_info.get("hp", {}).get("state", "?")
        mp_st = player_info.get("mp", {}).get("state", "?")
        print(f"怪物={mn}({conf}) 技能冷却={cd_count}个 HP={hp_st} MP={mp_st} [{t1-t0:.1f}s]")

    # 保存
    output_path = os.path.join(args.output_dir, "all_images_info.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    t_total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"[完成] {len(results)} 张图片处理完毕，耗时 {t_total:.1f}s")
    print(f"结果保存: {output_path}")

    # 统计
    detected = sum(1 for r in results
                   if r["monster"]["final_prediction"].get("monster_name") is not None)
    print(f"怪物识别成功: {detected}/{len(results)} 张")


if __name__ == "__main__":
    main()
