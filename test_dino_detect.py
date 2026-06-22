"""
测试 GroundingDINO 对指定图片的原始检测能力。

不做任何 UI 过滤、NMS、DINOv2 检索——只看 GroundingDINO 能框出什么。
所有框（无论得分高低）全部裁剪保存，方便人眼检查。

用法：
    python test_dino_detect.py \
        -i data/pic269.png \
        --box_threshold 0.10 \
        --output_dir data/guawu/huoyanguaitemp
"""

import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))

import torch
from PIL import Image, ImageDraw, ImageFont

from inference_on_a_image import load_image, load_model, get_grounding_output


def parse_args():
    p = argparse.ArgumentParser("Test GroundingDINO raw detection")
    p.add_argument("--image_path", "-i", required=True,
                   help="测试图片路径")
    p.add_argument("--config_file", "-c", default="groundingdino/config/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--checkpoint_path", "-p", default="weights/groundingdino_swint_ogc.pth")
    p.add_argument("--text_prompt", "-t", default=(
        "enemy monster . game enemy . small monster . creature . "
        "humanoid enemy . beast enemy . insect monster ."))
    p.add_argument("--box_threshold", type=float, default=0.20,
                   help="检测阈值，与 detect_and_retrieve_demo.py 默认值一致")
    p.add_argument("--text_threshold", type=float, default=0.25)
    p.add_argument("--output_dir", "-o", default="data/guawu/huoyanguaitemp",
                   help="裁剪结果保存目录")
    p.add_argument("--cpu-only", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.image_path):
        print(f"[err] image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载图片
    image_pil, image_tensor = load_image(args.image_path)
    W, H = image_pil.size
    print(f"图片: {args.image_path} ({W}x{H})")
    print(f"prompt: {args.text_prompt}")
    print(f"box_threshold: {args.box_threshold}")
    print(f"text_threshold: {args.text_threshold}")
    print()

    # GroundingDINO 推理
    model = load_model(args.config_file, args.checkpoint_path, cpu_only=args.cpu_only)
    boxes_filt, pred_phrases = get_grounding_output(
        model, image_tensor, args.text_prompt,
        args.box_threshold, args.text_threshold,
        cpu_only=args.cpu_only, token_spans=None,
    )
    print(f"原始检测框数量: {len(boxes_filt)}")
    print("=" * 80)

    if len(boxes_filt) == 0:
        print("[!] 没有检测到任何目标，尝试继续降低 --box_threshold")
        return

    # 在原图上画所有框
    vis_img = image_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(vis_img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # 打印每个框并保存 crop
    print(f"{'idx':<5}{'label':<20}{'score':<8}{'cx':<8}{'cy':<8}{'w':<8}{'h':<8}{'区域':<12}")
    print("-" * 80)

    for i, (box, label) in enumerate(zip(boxes_filt, pred_phrases)):
        cx, cy, bw, bh = (box * torch.Tensor([W, H, W, H])).tolist()
        x1 = int(cx - bw / 2)
        y1 = int(cy - bh / 2)
        x2 = int(cx + bw / 2)
        y2 = int(cy + bh / 2)

        # clip
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)

        # 归一化中心
        nx = cx / W
        ny = cy / H

        # 简单区域标注（方便看哪些是UI误检）
        zone = ""
        if nx > 0.72 and ny > 0.25:
            zone = "右侧技能"
        elif nx < 0.30 and ny < 0.20:
            zone = "左上状态"
        elif nx > 0.72 and ny < 0.25:
            zone = "右上地图"
        elif ny > 0.82:
            zone = "底部栏"
        elif ny < 0.12:
            zone = "顶部栏"
        elif nx < 0.25 and 0.35 < ny < 0.85:
            zone = "玩家区"
        else:
            zone = "场景"

        # 解析分数
        import re
        m = re.match(r"^(.*)\(([\d\.]+)\)$", label)
        if m:
            class_name = m.group(1).strip()
            score = float(m.group(2))
        else:
            class_name = label.strip()
            score = 0.0

        print(f"{i:<5}{class_name:<20}{score:<8.3f}"
              f"{cx:<8.0f}{cy:<8.0f}{bw:<8.0f}{bh:<8.0f}{zone:<12}")

        # 保存 crop
        crop = image_pil.crop((x1, y1, x2, y2))
        crop_name = f"{i:03d}_s{score:.2f}_{zone}_{class_name[:10]}.png"
        # 文件名去掉不安全字符
        crop_name = crop_name.replace("/", "_").replace(" ", "_")
        crop.save(os.path.join(args.output_dir, crop_name))

        # 画框
        color = (0, 255, 0) if zone == "场景" else (255, 0, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        txt = f"#{i} {score:.2f} {class_name[:8]}"
        draw.text((x1, max(0, y1 - 12)), txt, fill=color, font=font)

    # 保存标注大图
    vis_path = os.path.join(args.output_dir, "_all_detections.jpg")
    vis_img.save(vis_path, quality=92)

    print()
    print("=" * 80)
    print(f"[done] 共 {len(boxes_filt)} 个检测框")
    print(f"  所有 crop -> {args.output_dir}/")
    print(f"  标注大图  -> {vis_path}")
    print()
    print("绿框 = 场景区域（可能是怪物）")
    print("红框 = UI/玩家区域（大概率误检）")
    print()
    print("请人眼检查：哪些 crop 是真正的火焰怪？")
    print("如果火焰怪都不在检测结果里，说明 GroundingDINO + 当前 prompt 召回不了它。")


if __name__ == "__main__":
    main()
