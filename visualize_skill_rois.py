"""
可视化 111skill.json 里所有技能的 button_roi 与 number_roi，画在原图上。

用法：
    python visualize_skill_rois.py \
        --image_path data/skill/img.png \
        --skill_config data/skill/111skill.json \
        --output_path outputs/skill_rois_vis.jpg
"""

import argparse
import os

import cv2

from skill_reader.roi_utils import load_skill_config, maybe_rescale_rois


COLOR_BUTTON = (0, 220, 0)     # 绿色：button_roi
COLOR_NUMBER = (0, 0, 255)     # 红色：number_roi
COLOR_TEXT_BG = (50, 50, 50)


def main():
    p = argparse.ArgumentParser("Visualize skill ROIs")
    p.add_argument("--image_path", required=True)
    p.add_argument("--skill_config", default="data/skill/111skill.json")
    p.add_argument("--output_path", default="outputs/skill_rois_vis.jpg")
    args = p.parse_args()

    img = cv2.imread(args.image_path)
    if img is None:
        raise RuntimeError(f"failed to load image: {args.image_path}")
    H, W = img.shape[:2]

    cfg = load_skill_config(args.skill_config)
    cfg, scale_info = maybe_rescale_rois(cfg, W, H)

    if scale_info["rescaled"]:
        print(f"[warn] image size {W}x{H} != config {scale_info['config_size']}, "
              f"auto rescaled (sx={scale_info['scale_x']}, sy={scale_info['scale_y']})")
    else:
        print(f"[ok] image size matches config: {W}x{H}")

    vis = img.copy()
    for s in cfg["skills"]:
        bx1, by1, bx2, by2 = s["button_roi"]
        nx1, ny1, nx2, ny2 = s["number_roi"]

        cv2.rectangle(vis, (bx1, by1), (bx2, by2), COLOR_BUTTON, 2)
        cv2.rectangle(vis, (nx1, ny1), (nx2, ny2), COLOR_NUMBER, 1)

        label = f"{s['slot_id']} ({s['name']})"
        # 文本背景：避免叠在图标上看不见
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(0, by1 - 6)
        cv2.rectangle(vis, (bx1, ty - th - 4), (bx1 + tw + 4, ty + 2),
                      COLOR_TEXT_BG, -1)
        cv2.putText(vis, label, (bx1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    cv2.imwrite(args.output_path, vis)
    print(f"[done] saved -> {args.output_path}")
    print(f"  绿框 = button_roi   红框 = number_roi   共 {len(cfg['skills'])} 个技能")


if __name__ == "__main__":
    main()
