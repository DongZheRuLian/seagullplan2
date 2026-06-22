"""
可视化 player_config.json 中的 HP/MP ROI，画在原图上确认位置。

用法：
    python player_state_reader/visualize_player_rois.py \
        --image_path data/dnf-PIC/pic025.png \
        --config data/player/player_config.json \
        --output_path outputs/player_rois_vis.jpg
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from player_state_reader.read_player_state import load_player_config, rescale_player_rois


# 颜色定义
COLORS = {
    "hp_text_roi": (0, 0, 255),    # 红
    "mp_text_roi": (255, 0, 0),    # 蓝
    "hp_bar_roi": (0, 140, 255),   # 橙
    "mp_bar_roi": (255, 255, 0),   # 青
}


def main():
    p = argparse.ArgumentParser("Visualize player HP/MP ROIs")
    p.add_argument("--image_path", "-i", required=True)
    p.add_argument("--config", default="data/player/player_config.json")
    p.add_argument("--output_path", "-o", default="outputs/player_rois_vis.jpg")
    args = p.parse_args()

    img = cv2.imread(args.image_path)
    if img is None:
        raise RuntimeError(f"failed to load image: {args.image_path}")
    H, W = img.shape[:2]

    cfg = load_player_config(args.config)
    cfg, scale_info = rescale_player_rois(cfg, W, H)

    if scale_info["rescaled"]:
        print(f"[warn] image size {W}x{H} != config {scale_info['config_size']}, "
              f"auto rescaled (sx={scale_info['scale_x']}, sy={scale_info['scale_y']})")
    else:
        print(f"[ok] image size matches config: {W}x{H}")

    vis = img.copy()
    for roi_name, roi in cfg["rois"].items():
        x1, y1, x2, y2 = roi
        color = COLORS.get(roi_name, (0, 255, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, roi_name, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    cv2.imwrite(args.output_path, vis)
    print(f"[done] saved -> {args.output_path}")
    print(f"  红框 = hp_text_roi   蓝框 = mp_text_roi")
    print(f"  橙框 = hp_bar_roi    青框 = mp_bar_roi")


if __name__ == "__main__":
    main()
