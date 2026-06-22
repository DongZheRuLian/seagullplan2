"""
端到端 Demo：
GroundingDINO 检测 -> UI/面积过滤 -> NMS -> crop -> DINOv2 视觉检索 -> 多 crop 聚合

用法：
    python detect_and_retrieve_demo.py \
        --image_path data/img.png \
        --text_prompt "enemy monster . game enemy . small monster . creature . humanoid enemy . beast enemy . insect monster ." \
        --box_threshold 0.20 \
        --text_threshold 0.25 \
        --index_path rag_index_dinov2/monster_visual.index \
        --metadata_path rag_index_dinov2/monster_metadata.json \
        --model_name facebook/dinov2-small \
        --output_dir outputs/demo_test001 \
        --cpu-only
"""

import os

# macOS 上 PyTorch 和 FAISS 都自带 OpenMP，会触发 "OMP: Error #15"，先放行
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import re
import sys
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# 复用 demo/inference_on_a_image.py 里已经写好的函数
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
from inference_on_a_image import (  # noqa: E402
    load_image,
    load_model,
    get_grounding_output,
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


# ============================================================
# UI 区域 / 面积过滤
# ============================================================
def is_in_ui_region(nx: float, ny: float) -> Tuple[bool, str]:
    """根据归一化中心点坐标判断是否落在 UI 区域。返回 (是否UI, 区域名)"""
    # 右侧技能区
    if nx > 0.72 and ny > 0.25:
        return True, "right_skill"
    # 左上状态栏
    if nx < 0.30 and ny < 0.20:
        return True, "topleft_status"
    # 右上小地图
    if nx > 0.72 and ny < 0.25:
        return True, "topright_minimap"
    return False, ""


def filter_boxes(
    boxes_cxcywh_norm: torch.Tensor,
    pred_phrases: List[str],
    image_w: int,
    image_h: int,
    min_box_area_ratio: float,
    max_box_area_ratio: float,
) -> List[dict]:
    """
    输入：
        boxes_cxcywh_norm: (N,4) 归一化 cxcywh
        pred_phrases:      ["monster(0.45)", ...]
    返回：
        每个保留框的 dict 列表（含像素坐标 / 类别名 / 置信度 / 过滤原因）
    """
    keep = []
    full_area = float(image_w * image_h)
    for i, (box, label) in enumerate(zip(boxes_cxcywh_norm, pred_phrases)):
        cx, cy, bw, bh = (box * torch.Tensor([image_w, image_h, image_w, image_h])).tolist()
        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2
        area = bw * bh
        area_ratio = area / full_area if full_area > 0 else 0.0

        nx = cx / image_w
        ny = cy / image_h

        # 拆分类别名 + 置信度
        m = re.match(r"^(.*)\(([\d\.]+)\)$", label)
        if m:
            class_name = m.group(1).strip()
            score = float(m.group(2))
        else:
            class_name = label.strip()
            score = 0.0

        # 过滤逻辑
        in_ui, ui_name = is_in_ui_region(nx, ny)
        if in_ui:
            reason = f"ui:{ui_name}"
        elif area_ratio < min_box_area_ratio:
            reason = f"too_small:{area_ratio:.4f}"
        elif area_ratio > max_box_area_ratio:
            reason = f"too_large:{area_ratio:.4f}"
        elif (x2 - x1) <= 1 or (y2 - y1) <= 1:
            reason = "degenerate"
        else:
            reason = None

        keep.append({
            "raw_id": i,
            "label": class_name if class_name else "(empty)",
            "confidence": score,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center": [cx, cy],
            "width": bw,
            "height": bh,
            "area": area,
            "area_ratio": area_ratio,
            "filter_reason": reason,  # None 表示通过
        })
    return keep


# ============================================================
# 可视化
# ============================================================
def draw_detected_image(
    image_pil: Image.Image,
    valid_items: List[dict],
    crop_decisions: List[dict],
) -> Image.Image:
    """
    在原图上画出最终保留的检测框 + 决策结果。
    valid_items 与 crop_decisions 一一对应（顺序相同）。
    """
    img = image_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    palette = [
        (255, 99, 71), (60, 179, 113), (65, 105, 225), (255, 165, 0),
        (186, 85, 211), (32, 178, 170), (255, 215, 0), (220, 20, 60),
    ]

    for idx, (item, dec) in enumerate(zip(valid_items, crop_decisions)):
        x1, y1, x2, y2 = [int(v) for v in item["bbox_xyxy"]]
        color = palette[idx % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)

        label = f"#{idx+1} {dec['decision']}"
        if dec["decision"] != "uncertain":
            label += f" {dec['top1_score']:.2f}"

        # 文本背景
        if font is not None and hasattr(font, "getbbox"):
            tb = draw.textbbox((x1, max(0, y1 - 18)), label, font=font)
        else:
            tb = (x1, max(0, y1 - 18), x1 + 8 * len(label), max(0, y1 - 18) + 14)
        draw.rectangle(tb, fill=color)
        draw.text((tb[0], tb[1]), label, fill="white", font=font)

    return img


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser("Detect monsters and retrieve by DINOv2")
    # GroundingDINO 相关
    parser.add_argument("--config_file", "-c", type=str,
                        default="groundingdino/config/GroundingDINO_SwinT_OGC.py")
    parser.add_argument("--checkpoint_path", "-p", type=str,
                        default="weights/groundingdino_swint_ogc.pth")
    parser.add_argument("--image_path", "-i", type=str, required=True)
    parser.add_argument("--text_prompt", "-t", type=str,
                        default=("enemy monster . game enemy . small monster . creature . "
                                 "humanoid enemy . beast enemy . insect monster ."))
    parser.add_argument("--box_threshold", type=float, default=0.20)
    parser.add_argument("--text_threshold", type=float, default=0.25)

    # DINOv2 / FAISS 相关
    parser.add_argument("--model_name", type=str, default="facebook/dinov2-small")
    parser.add_argument("--index_path", type=str,
                        default="rag_index_dinov2/monster_visual.index")
    parser.add_argument("--metadata_path", type=str,
                        default="rag_index_dinov2/monster_metadata.json")

    # 决策 / 过滤参数
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--accept_score_threshold", type=float, default=0.70,
                        help="路径A：Top-1 score 达到此值时，margin 用 high_score_margin 即可")
    parser.add_argument("--high_score_margin", type=float, default=0.02,
                        help="路径A 的宽松 margin（高分豁免）：score 够高时只要稍微领先就接受")
    parser.add_argument("--min_score", type=float, default=0.30,
                        help="路径B：Top-1 score 至少达到此值（防噪声下限）")
    parser.add_argument("--margin_threshold", type=float, default=0.05,
                        help="路径B 的 margin 阈值（中分时要求明显领先才接受）")
    parser.add_argument("--min_box_area_ratio", type=float, default=0.001)
    parser.add_argument("--max_box_area_ratio", type=float, default=0.50)
    parser.add_argument("--nms_iou", type=float, default=0.5,
                        help="class-agnostic NMS IoU 阈值；设 1.0 则关闭 NMS")

    # 输出
    parser.add_argument("--output_dir", "-o", type=str, default="outputs/demo_run")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    crops_dir = os.path.join(args.output_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    device = select_device(cpu_only=args.cpu_only)

    # ============================================================
    # 1. GroundingDINO 检测
    # ============================================================
    print("=" * 60)
    print("[1/5] GroundingDINO detection")
    print("=" * 60)
    image_pil, image_tensor = load_image(args.image_path)
    W, H = image_pil.size
    print(f"image: {args.image_path}  ({W}x{H})")
    print(f"prompt: {args.text_prompt}")

    model = load_model(args.config_file, args.checkpoint_path,
                       cpu_only=args.cpu_only)
    boxes_filt, pred_phrases = get_grounding_output(
        model, image_tensor, args.text_prompt,
        args.box_threshold, args.text_threshold,
        cpu_only=args.cpu_only, token_spans=None,
    )
    print(f"raw detections: {len(boxes_filt)}")

    # ============================================================
    # 2. UI / 面积过滤 + class-agnostic NMS
    # ============================================================
    print("\n" + "=" * 60)
    print("[2/5] Filter UI / area + NMS")
    print("=" * 60)
    all_items = filter_boxes(
        boxes_filt, pred_phrases, W, H,
        args.min_box_area_ratio, args.max_box_area_ratio,
    )
    passed = [it for it in all_items if it["filter_reason"] is None]
    dropped = [it for it in all_items if it["filter_reason"] is not None]
    print(f"after filter: {len(passed)} kept, {len(dropped)} dropped")
    for it in dropped:
        print(f"  drop raw_id={it['raw_id']:<3} reason={it['filter_reason']:<22} "
              f"label={it['label']!r} conf={it['confidence']:.2f}")

    # NMS
    valid_items: List[dict] = []
    if passed:
        if args.nms_iou < 1.0:
            xyxy = np.array([it["bbox_xyxy"] for it in passed], dtype=np.float32)
            scores = np.array([it["confidence"] for it in passed], dtype=np.float32)
            keep_idx = class_agnostic_nms(xyxy, scores, iou_threshold=args.nms_iou)
            valid_items = [passed[i] for i in keep_idx]
            print(f"after NMS(iou={args.nms_iou}): {len(valid_items)} kept "
                  f"(removed {len(passed) - len(valid_items)} duplicates)")
        else:
            valid_items = passed
            print("NMS disabled (nms_iou >= 1.0)")

    if not valid_items:
        print("\n[!] No valid monster boxes. Exit.")
        # 仍然写一个空结果
        result = {
            "image_path": args.image_path,
            "image_size": {"width": W, "height": H},
            "num_detected_boxes": len(boxes_filt),
            "num_valid_boxes": 0,
            "crop_results": [],
            "final_prediction": {
                "monster_name": None,
                "confidence": "uncertain",
                "valid_count": 0,
                "uncertain_count": 0,
            },
        }
        with open(os.path.join(args.output_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return

    # ============================================================
    # 3. 裁剪 crop
    # ============================================================
    print("\n" + "=" * 60)
    print("[3/5] Crop monsters")
    print("=" * 60)
    crops: List[Image.Image] = []
    crop_paths: List[str] = []
    for idx, it in enumerate(valid_items, start=1):
        x1, y1, x2, y2 = it["bbox_xyxy"]
        x1 = max(0, int(x1)); y1 = max(0, int(y1))
        x2 = min(W, int(x2)); y2 = min(H, int(y2))
        crop = image_pil.crop((x1, y1, x2, y2))
        crop_path = os.path.join(crops_dir, f"crop_{idx:03d}.png")
        crop.save(crop_path)
        crops.append(crop)
        crop_paths.append(crop_path)
        print(f"  crop_{idx:03d} -> {crop_path}  "
              f"({x2-x1}x{y2-y1}, label={it['label']!r}, conf={it['confidence']:.2f})")

    # ============================================================
    # 4. DINOv2 + FAISS 视觉检索
    # ============================================================
    print("\n" + "=" * 60)
    print("[4/5] DINOv2 + FAISS retrieval")
    print("=" * 60)
    encoder = DinoV2Encoder(model_name=args.model_name, device=device)
    index = load_faiss_index(args.index_path)
    metadata = load_metadata(args.metadata_path)
    print(f"index ntotal = {index.ntotal}, "
          f"categories = {len(set(m.monster_name for m in metadata))}")

    crop_embeddings = encoder.encode_images(crops)
    crop_results = []
    crop_decisions_for_aggr = []

    for i, (it, crop_path, emb) in enumerate(zip(valid_items, crop_paths, crop_embeddings), start=1):
        topk = search_topk_by_class(index, metadata, emb, top_k=args.top_k)
        decision, top1_score = decide_for_crop(
            topk,
            accept_score_threshold=args.accept_score_threshold,
            margin_threshold=args.margin_threshold,
            min_score=args.min_score,
            high_score_margin=args.high_score_margin,
        )

        print(f"\ncrop_{i:03d} ({os.path.basename(crop_path)}):")
        for j, r in enumerate(topk, start=1):
            print(f"  Top-{j}: {r['monster_name']:<14} "
                  f"score={r['score']:.4f}  sample={r['sample_path']}")
        print(f"  Decision: {decision}")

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
        crop_decisions_for_aggr.append({
            "decision": decision,
            "top1_score": top1_score,
        })

    # ============================================================
    # 5. 多 crop 聚合
    # ============================================================
    print("\n" + "=" * 60)
    print("[5/5] Aggregate")
    print("=" * 60)
    final = aggregate_crop_decisions(crop_decisions_for_aggr)
    print(f"Final prediction:")
    print(f"  monster_name    = {final['monster_name']}")
    print(f"  confidence      = {final['confidence']}")
    print(f"  valid_count     = {final['valid_count']}")
    print(f"  uncertain_count = {final['uncertain_count']}")
    print(f"  vote_detail     = {final['vote_detail']}")

    # ============================================================
    # 保存：可视化 / crop_retrieval.json / result.json
    # ============================================================
    detected_img = draw_detected_image(image_pil, valid_items, crop_decisions_for_aggr)
    detected_path = os.path.join(args.output_dir, "detected.jpg")
    detected_img.convert("RGB").save(detected_path, quality=92)

    crop_retrieval_path = os.path.join(args.output_dir, "crop_retrieval.json")
    with open(crop_retrieval_path, "w", encoding="utf-8") as f:
        json.dump({
            "image_path": args.image_path,
            "image_size": {"width": W, "height": H},
            "params": {
                "box_threshold": args.box_threshold,
                "text_threshold": args.text_threshold,
                "top_k": args.top_k,
                "accept_score_threshold": args.accept_score_threshold,
                "high_score_margin": args.high_score_margin,
                "min_score": args.min_score,
                "margin_threshold": args.margin_threshold,
                "min_box_area_ratio": args.min_box_area_ratio,
                "max_box_area_ratio": args.max_box_area_ratio,
                "nms_iou": args.nms_iou,
                "model_name": args.model_name,
            },
            "crop_results": crop_results,
        }, f, ensure_ascii=False, indent=2)

    result_path = os.path.join(args.output_dir, "result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({
            "image_path": args.image_path,
            "image_size": {"width": W, "height": H},
            "num_detected_boxes": len(boxes_filt),
            "num_valid_boxes": len(valid_items),
            "crop_results": crop_results,
            "final_prediction": final,
        }, f, ensure_ascii=False, indent=2)

    print("\n[done] outputs saved:")
    print(f"  {detected_path}")
    print(f"  {crops_dir}/")
    print(f"  {crop_retrieval_path}")
    print(f"  {result_path}")


if __name__ == "__main__":
    main()
