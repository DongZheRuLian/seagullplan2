"""
滑窗 RAG 端到端入口脚本。

流程：
    截图 → 多尺度滑窗 → DINOv2 编码 → FAISS 检索 → 分数过滤 → NMS → 聚合
    → 输出 result.json（与 detect_and_retrieve_demo.py 完全相同格式）

用法：
    python -m sliding_window_rag.detect \
        -i data/pic269.png \
        -o outputs/sw_test \
        --cpu-only

    # 也可以直接调整场景区域和窗口参数
    python -m sliding_window_rag.detect \
        -i data/pic269.png \
        --bg_score_threshold 0.50 \
        --window_scales 0.12 0.18 0.25 \
        -o outputs/sw_test2
"""

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 复用已有的 RAG 模块（不修改原代码）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rag.visual_rag import (
    DinoV2Encoder,
    aggregate_crop_decisions,
    decide_for_crop,
    load_faiss_index,
    load_metadata,
    search_topk_by_class,
    select_device,
)

from sliding_window_rag.window_detector import (
    WindowConfig,
    filter_by_score,
    generate_windows,
    nms_windows,
)


def parse_args():
    p = argparse.ArgumentParser(
        "Sliding-Window RAG: detect monsters without GroundingDINO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 输入/输出
    p.add_argument("--image_path", "-i", required=True, help="游戏截图路径")
    p.add_argument("--output_dir", "-o", default="outputs/sw_run",
                   help="结果保存目录")

    # DINOv2 / FAISS
    p.add_argument("--model_name", default="facebook/dinov2-small")
    p.add_argument("--index_path", default="rag_index_dinov2/monster_visual.index")
    p.add_argument("--metadata_path", default="rag_index_dinov2/monster_metadata.json")

    # 滑窗参数
    p.add_argument("--scene_region", nargs=4, type=float,
                   default=[0.05, 0.12, 0.72, 0.82],
                   metavar=("X1", "Y1", "X2", "Y2"),
                   help="场景区域（归一化坐标），排除 UI")
    p.add_argument("--window_scales", nargs="+", type=float,
                   default=[0.15, 0.25],
                   help="窗口尺寸比例（相对图像短边）")
    p.add_argument("--stride_ratio", type=float, default=0.7,
                   help="步进比例（相对窗口尺寸）")
    p.add_argument("--bg_score_threshold", type=float, default=0.45,
                   help="背景过滤阈值：低于此分数的窗口视为背景丢弃")
    p.add_argument("--nms_iou", type=float, default=0.4)

    # 检索决策参数（与原方案一致）
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--accept_score_threshold", type=float, default=0.70)
    p.add_argument("--high_score_margin", type=float, default=0.02)
    p.add_argument("--min_score", type=float, default=0.30)
    p.add_argument("--margin_threshold", type=float, default=0.05)

    # 运行时
    p.add_argument("--cpu-only", action="store_true", default=True)
    p.add_argument("--no_save_crops", action="store_true",
                   help="不保存中间 crop 图片")
    p.add_argument("--verbose", "-v", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.image_path):
        print(f"[err] image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    crops_dir = os.path.join(args.output_dir, "crops")
    if not args.no_save_crops:
        os.makedirs(crops_dir, exist_ok=True)

    # ============================================================
    # 1. 加载图片
    # ============================================================
    image_pil = Image.open(args.image_path).convert("RGB")
    W, H = image_pil.size
    print(f"[1/5] 图片: {args.image_path} ({W}x{H})")

    # ============================================================
    # 2. 生成滑窗
    # ============================================================
    config = WindowConfig(
        scene_x1=args.scene_region[0],
        scene_y1=args.scene_region[1],
        scene_x2=args.scene_region[2],
        scene_y2=args.scene_region[3],
        window_scales=tuple(args.window_scales),
        stride_ratio=args.stride_ratio,
        bg_score_threshold=args.bg_score_threshold,
        nms_iou=args.nms_iou,
    )

    windows = generate_windows(W, H, config)
    print(f"[2/5] 滑窗生成: {len(windows)} 个候选窗口")
    if args.verbose:
        print(f"      场景区域: ({config.scene_x1}, {config.scene_y1}) -> "
              f"({config.scene_x2}, {config.scene_y2})")
        print(f"      窗口尺寸: {config.window_scales}")
        print(f"      步进比例: {config.stride_ratio}")

    if not windows:
        print("[!] 没有生成任何窗口，请检查场景区域参数")
        return

    # ============================================================
    # 3. DINOv2 编码所有窗口 + FAISS 检索
    # ============================================================
    print(f"[3/5] DINOv2 编码 + FAISS 检索 ...")
    t0 = time.time()

    device = select_device(cpu_only=args.cpu_only)
    encoder = DinoV2Encoder(model_name=args.model_name, device=device)
    index = load_faiss_index(args.index_path)
    metadata = load_metadata(args.metadata_path)

    # 裁剪所有窗口为 PIL Image
    window_crops: List[Image.Image] = []
    for win in windows:
        x1, y1, x2, y2 = win
        crop = image_pil.crop((x1, y1, x2, y2))
        window_crops.append(crop)

    # 批量编码（分批避免 OOM）
    BATCH_SIZE = 16
    all_embeddings_list = []
    for batch_start in range(0, len(window_crops), BATCH_SIZE):
        batch = window_crops[batch_start:batch_start + BATCH_SIZE]
        batch_emb = encoder.encode_images(batch)
        all_embeddings_list.append(batch_emb)
        if args.verbose and batch_start % (BATCH_SIZE * 5) == 0:
            print(f"      编码进度: {batch_start + len(batch)}/{len(window_crops)}")
    all_embeddings = np.concatenate(all_embeddings_list, axis=0)

    # 对每个窗口做 FAISS 检索，取 top1 分数用于过滤
    top1_scores = np.zeros(len(windows), dtype=np.float32)
    window_topk_results = []

    for i, emb in enumerate(all_embeddings):
        topk = search_topk_by_class(index, metadata, emb, top_k=args.top_k)
        window_topk_results.append(topk)
        if topk:
            top1_scores[i] = topk[0]["score"]

    t1 = time.time()
    print(f"      编码+检索耗时: {t1 - t0:.1f}s")

    # ============================================================
    # 4. 分数过滤 + NMS
    # ============================================================
    print(f"[4/5] 过滤 + NMS ...")

    # 过滤背景
    kept_windows, kept_scores, kept_indices = filter_by_score(
        windows, top1_scores, config.bg_score_threshold,
    )
    print(f"      分数过滤 (>= {config.bg_score_threshold}): "
          f"{len(kept_windows)} 个保留 / {len(windows)} 个总计")

    if not kept_windows:
        print("[!] 所有窗口分数都低于阈值，未检测到怪物")
        result = _empty_result(args.image_path, W, H, len(windows))
        _save_result(result, args.output_dir)
        return

    # NMS
    nms_keep = nms_windows(kept_windows, kept_scores, iou_threshold=config.nms_iou)
    final_windows = [kept_windows[i] for i in nms_keep]
    final_indices = [kept_indices[i] for i in nms_keep]
    final_scores = kept_scores[nms_keep]
    print(f"      NMS (iou={config.nms_iou}): {len(final_windows)} 个保留")

    # ============================================================
    # 5. 决策 + 聚合
    # ============================================================
    print(f"[5/5] 决策 + 聚合 ...")

    crop_results = []
    crop_decisions_for_aggr = []

    for rank, (win_idx, win) in enumerate(zip(final_indices, final_windows), start=1):
        x1, y1, x2, y2 = win
        topk = window_topk_results[win_idx]

        decision, top1_score = decide_for_crop(
            topk,
            accept_score_threshold=args.accept_score_threshold,
            margin_threshold=args.margin_threshold,
            min_score=args.min_score,
            high_score_margin=args.high_score_margin,
        )

        # 保存 crop
        crop_path = ""
        if not args.no_save_crops:
            crop = window_crops[win_idx]
            crop_path = os.path.join(crops_dir, f"crop_{rank:03d}.png")
            crop.save(crop_path)

        crop_results.append({
            "crop_id": rank,
            "crop_path": crop_path,
            "bbox_xyxy": [round(v, 2) for v in [x1, y1, x2, y2]],
            "groundingdino_label": "(sliding_window)",
            "groundingdino_score": round(float(final_scores[rank - 1]), 4),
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

        if args.verbose:
            print(f"\n  crop_{rank:03d} [{x1},{y1},{x2},{y2}]:")
            for j, r in enumerate(topk, start=1):
                print(f"    Top-{j}: {r['monster_name']:<14} score={r['score']:.4f}")
            print(f"    Decision: {decision} (score={top1_score:.4f})")

    # 聚合
    final = aggregate_crop_decisions(crop_decisions_for_aggr)

    # ============================================================
    # 输出
    # ============================================================
    result = {
        "image_path": args.image_path,
        "image_size": {"width": W, "height": H},
        "detection_method": "sliding_window",
        "num_candidate_windows": len(windows),
        "num_valid_boxes": len(final_windows),
        "crop_results": crop_results,
        "final_prediction": final,
    }

    _save_result(result, args.output_dir)

    # 画可视化图
    _draw_result(image_pil, final_windows, crop_decisions_for_aggr, args.output_dir)

    # 打印最终结果
    print("\n" + "=" * 60)
    print("【滑窗 RAG 结果】")
    print("=" * 60)
    print(f"  怪物: {final.get('monster_name') or '(uncertain)'}")
    print(f"  置信度: {final.get('confidence')}")
    print(f"  有效框: {final.get('valid_count')}")
    print(f"  不确定框: {final.get('uncertain_count')}")
    if final.get("vote_detail"):
        print(f"  投票: {final['vote_detail']}")
    print(f"\n  结果保存: {args.output_dir}/")


def _empty_result(image_path: str, w: int, h: int, n_windows: int) -> dict:
    return {
        "image_path": image_path,
        "image_size": {"width": w, "height": h},
        "detection_method": "sliding_window",
        "num_candidate_windows": n_windows,
        "num_valid_boxes": 0,
        "crop_results": [],
        "final_prediction": {
            "monster_name": None,
            "confidence": "uncertain",
            "valid_count": 0,
            "uncertain_count": 0,
            "vote_detail": {},
        },
    }


def _save_result(result: dict, output_dir: str):
    path = os.path.join(output_dir, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def _draw_result(
    image_pil: Image.Image,
    windows: List[List[int]],
    crop_decisions: List[dict],
    output_dir: str,
):
    """在原图上画检测结果。"""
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

    for idx, (win, dec) in enumerate(zip(windows, crop_decisions)):
        x1, y1, x2, y2 = win
        color = palette[idx % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"#{idx+1} {dec['decision']}"
        if dec["decision"] != "uncertain":
            label += f" {dec['top1_score']:.2f}"

        # 文本背景
        draw.text((x1, max(0, y1 - 14)), label, fill=color, font=font)

    path = os.path.join(output_dir, "detected.jpg")
    img.save(path, quality=92)


if __name__ == "__main__":
    main()
