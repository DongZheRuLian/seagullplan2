"""
读取 DNF 手游截图中所有技能的状态。

主流程：
    截图 + 111skill.json
    -> 自动按图像分辨率缩放 ROI
    -> 对每个技能：
         button_roi 裁剪 -> 保存
         number_roi 裁剪 -> 保存
         图像规则判断 available / cooldown
         如果 cooldown_reading=true 且规则=cooldown，再做 OCR 读数字
    -> 输出 skill_state.json
    -> 生成自然语言 skill_context.txt

用法：
    python read_skill_state.py \
        --image_path data/skill/img.png \
        --skill_config data/skill/111skill.json \
        --output_dir outputs/skill_run01
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Optional

import cv2

# macOS 上 OpenMP 兼容性
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from skill_reader.roi_utils import load_skill_config, maybe_rescale_rois, crop_roi
from skill_reader.status_classifier import classify_skill_status
from skill_reader.ocr_engine import ocr_number
from skill_reader.context_builder import build_skill_context


def parse_args():
    p = argparse.ArgumentParser("Read skill state from a screenshot")
    p.add_argument("--image_path", "-i", required=True,
                   help="DNF 截图路径")
    p.add_argument("--skill_config", default="data/skill/111skill.json")
    p.add_argument("--output_dir", "-o", default="",
                   help="输出目录；不传则自动 outputs/skill_<图名>_<时间戳>/")

    # 图像规则
    p.add_argument("--bright_threshold", type=float, default=0.10,
                   help="number_roi 亮像素占比 > 此值则判 cooldown")
    # OCR
    p.add_argument("--ocr_upper_limit", type=int, default=60,
                   help="OCR 数字校验上限；超过此值的识别结果会被丢弃")
    p.add_argument("--no_ocr", action="store_true",
                   help="跳过 OCR，仅图像规则判断 available/cooldown")
    p.add_argument("--no_save_crops", action="store_true",
                   help="不保存每个技能的 button/number crop 小图")
    return p.parse_args()


def fuse_decision(rule: str, ocr_int: Optional[int]) -> dict:
    """
    简化策略：OCR 是唯一决策源。
        OCR 读到数字 → cooldown，剩余秒数=数字
        OCR 没读到   → available

    依据：DNF 手游冷却中按钮会被半透明蒙版覆盖、中央显示金黄色冷却数字。
    OCR 读出数字，几乎一定是真在冷却；OCR 读不出，几乎一定就是可用。
    rule 字段仅作为调试参考，不参与决策。
    """
    if ocr_int is not None:
        return {"status": "cooldown", "cooldown_seconds": ocr_int,
                "status_source": "ocr", "confidence": "high"}
    return {"status": "available", "cooldown_seconds": 0,
            "status_source": "ocr_no_digit", "confidence": "high"}


def main():
    args = parse_args()

    if not os.path.exists(args.image_path):
        print(f"[err] image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    # —— 决定输出目录 ——
    if args.output_dir:
        output_dir = args.output_dir
    else:
        stem = os.path.splitext(os.path.basename(args.image_path))[0]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("outputs", f"skill_{stem}_{ts}")
    os.makedirs(output_dir, exist_ok=True)
    crops_dir = os.path.join(output_dir, "crops")
    crops_vis_dir = os.path.join(output_dir, "crops_vis")
    if not args.no_save_crops:
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(crops_vis_dir, exist_ok=True)

    # —— 加载图 + 配置 ——
    img = cv2.imread(args.image_path)
    if img is None:
        print(f"[err] failed to read image: {args.image_path}", file=sys.stderr)
        sys.exit(1)
    H, W = img.shape[:2]

    cfg = load_skill_config(args.skill_config)
    cfg, scale_info = maybe_rescale_rois(cfg, W, H)
    if scale_info["rescaled"]:
        print(f"[warn] image size {W}x{H} != config size {scale_info['config_size']}, "
              f"auto rescaled (sx={scale_info['scale_x']}, sy={scale_info['scale_y']})")

    # —— 遍历每个技能 ——
    skill_states = []
    print(f"\n{'slot':<14}{'name':<10}{'cd_read':<8}"
          f"{'rule':<11}{'bright':<8}{'ocr_raw':<14}"
          f"{'cd_sec':<8}{'status':<10}")
    print("-" * 90)

    for s in cfg["skills"]:
        slot_id = s["slot_id"]
        name = s.get("name", slot_id)
        cd_read = bool(s.get("cooldown_reading", True))

        # 裁剪原始 crop
        button_crop = crop_roi(img, s["button_roi"])
        number_crop = crop_roi(img, s["number_roi"])

        if not args.no_save_crops:
            cv2.imwrite(os.path.join(crops_dir, f"{slot_id}_button.png"), button_crop)
            cv2.imwrite(os.path.join(crops_dir, f"{slot_id}_number.png"), number_crop)

            # 调试用：button crop 上叠加 number_roi 的相对位置（红框 + slot_id 标签）
            bx1, by1 = s["button_roi"][0], s["button_roi"][1]
            nx1, ny1, nx2, ny2 = s["number_roi"]
            # 把 number_roi 转换到 button_crop 的局部坐标系
            rel = (nx1 - bx1, ny1 - by1, nx2 - bx1, ny2 - by1)
            btn_vis = button_crop.copy()
            cv2.rectangle(btn_vis, (rel[0], rel[1]), (rel[2], rel[3]),
                          (0, 0, 255), 2)
            cv2.putText(btn_vis, slot_id, (4, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2,
                        cv2.LINE_AA)
            # 放大 3 倍便于直接看
            btn_vis_x3 = cv2.resize(
                btn_vis, (btn_vis.shape[1] * 3, btn_vis.shape[0] * 3),
                interpolation=cv2.INTER_NEAREST,
            )
            cv2.imwrite(os.path.join(crops_vis_dir,
                                     f"{slot_id}_button_with_numroi.png"),
                        btn_vis_x3)

            # number_roi 单独放大 4 倍
            num_x4 = cv2.resize(
                number_crop,
                (number_crop.shape[1] * 4, number_crop.shape[0] * 4),
                interpolation=cv2.INTER_NEAREST,
            )
            cv2.imwrite(os.path.join(crops_vis_dir,
                                     f"{slot_id}_number_x4.png"),
                        num_x4)

        # 不读冷却的技能：直接 available
        if not cd_read:
            entry = {
                "slot_id": slot_id,
                "name": name,
                "status": "available",
                "cooldown_seconds": 0,
                "ocr_raw": "",
                "ocr_text": "",
                "image_features": {"rule_decision": "skipped"},
                "status_source": "default_rule",
                "confidence": "default",
                "skill_type": s.get("skill_type", []),
                "description": s.get("description", ""),
                "usage": s.get("usage", ""),
                "button_roi": s["button_roi"],
                "number_roi": s["number_roi"],
            }
            skill_states.append(entry)
            print(f"{slot_id:<14}{name[:8]:<10}{'no':<8}"
                  f"{'-':<11}{'-':<8}{'-':<14}"
                  f"{0:<8}{'available':<10}")
            continue

        # 图像规则（仅作辅助信息，保留方便对比）
        rule_decision, features = classify_skill_status(
            number_crop, bright_threshold=args.bright_threshold,
        )

        # OCR：直接对整个 button_roi 跑（不再依赖 number_roi）
        # 策略：OCR 读到数字 → cooldown，否则 → available
        ocr_raw, ocr_clean, ocr_int = ("", "", None)
        if not args.no_ocr:
            ocr_raw, ocr_clean, ocr_int = ocr_number(
                button_crop, upper_limit=args.ocr_upper_limit,
            )

        fused = fuse_decision(rule_decision, ocr_int)

        entry = {
            "slot_id": slot_id,
            "name": name,
            "status": fused["status"],
            "cooldown_seconds": fused["cooldown_seconds"],
            "ocr_raw": ocr_raw,
            "ocr_text": ocr_clean,
            "image_features": features,
            "status_source": fused["status_source"],
            "confidence": fused["confidence"],
            "skill_type": s.get("skill_type", []),
            "description": s.get("description", ""),
            "usage": s.get("usage", ""),
            "button_roi": s["button_roi"],
            "number_roi": s["number_roi"],
        }
        skill_states.append(entry)

        cd_disp = entry["cooldown_seconds"] if entry["cooldown_seconds"] != 0 else "-"
        print(f"{slot_id:<14}{name[:8]:<10}{'yes':<8}"
              f"{rule_decision:<11}{features['bright_ratio']:<8.4f}"
              f"{(ocr_raw or '-')[:12]:<14}"
              f"{str(cd_disp):<8}{entry['status']:<10}")

    # —— 输出 ——
    out = {
        "image_path": args.image_path,
        "image_size": {"width": W, "height": H},
        "skill_config": args.skill_config,
        "params": {
            "bright_threshold": args.bright_threshold,
            "ocr_upper_limit": args.ocr_upper_limit,
            "no_ocr": args.no_ocr,
        },
        "rescale_info": scale_info,
        "skill_states": skill_states,
    }
    with open(os.path.join(output_dir, "skill_state.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    context = build_skill_context(skill_states)
    with open(os.path.join(output_dir, "skill_context.txt"), "w", encoding="utf-8") as f:
        f.write(context + "\n")

    print("\n" + "=" * 60)
    print("【skill_context.txt】")
    print("=" * 60)
    print(context)
    print()
    print(f"[done] saved -> {output_dir}/")
    print("  - skill_state.json")
    print("  - skill_context.txt")
    if not args.no_save_crops:
        print(f"  - crops/      ({len(skill_states) * 2} files, 原始小图)")
        print(f"  - crops_vis/  ({len(skill_states) * 2} files, "
              f"button 上叠加 number_roi + number 放大 4 倍)")


if __name__ == "__main__":
    main()
