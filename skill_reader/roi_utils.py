"""
ROI 工具：
- 加载 111skill.json
- 自动按图像分辨率缩放 ROI（防止换分辨率截图导致全废）
- 安全裁剪
"""

from __future__ import annotations

import copy
import json
import os
from typing import List, Tuple

import numpy as np


def load_skill_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"skill config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def derive_number_roi(button_roi: List[int],
                      shrink: float = 0.55) -> List[int]:
    """
    如果 111skill.json 里没显式给 number_roi，就从 button_roi 中央按 shrink 比例取一块。
    shrink=0.55 表示中央占 button 宽高的 55%（数字一般居中且只占按钮中间一半区域）。
    """
    x1, y1, x2, y2 = button_roi
    w = x2 - x1
    h = y2 - y1
    mx = (x1 + x2) // 2
    my = (y1 + y2) // 2
    half_w = int(w * shrink / 2)
    half_h = int(h * shrink / 2)
    return [mx - half_w, my - half_h, mx + half_w, my + half_h]


def maybe_rescale_rois(skill_cfg: dict, image_w: int, image_h: int) -> Tuple[dict, dict]:
    """
    1. 如果某个技能缺 number_roi，按 button_roi 中央自动派生。
    2. 如果实际图像尺寸 != skill_cfg.image_size，按比例缩放所有 ROI。
    返回 (新 cfg, 缩放信息字典)
    """
    cfg = copy.deepcopy(skill_cfg)

    # 先补全缺失的 number_roi
    for s in cfg.get("skills", []):
        if "button_roi" not in s:
            raise ValueError(f"skill {s.get('slot_id')!r} missing button_roi")
        if not s.get("number_roi"):
            s["number_roi"] = derive_number_roi(s["button_roi"])
            s["_number_roi_auto"] = True  # 标记：自动派生的

    cfg_w = cfg.get("image_size", {}).get("width")
    cfg_h = cfg.get("image_size", {}).get("height")

    info = {
        "config_size": [cfg_w, cfg_h],
        "image_size": [image_w, image_h],
        "rescaled": False,
        "scale_x": 1.0,
        "scale_y": 1.0,
    }
    if not cfg_w or not cfg_h:
        return cfg, info
    if cfg_w == image_w and cfg_h == image_h:
        return cfg, info

    sx = image_w / cfg_w
    sy = image_h / cfg_h
    info.update({"rescaled": True, "scale_x": round(sx, 4), "scale_y": round(sy, 4)})

    for s in cfg.get("skills", []):
        for key in ("button_roi", "number_roi"):
            if key in s and s[key] is not None:
                x1, y1, x2, y2 = s[key]
                s[key] = [
                    int(round(x1 * sx)), int(round(y1 * sy)),
                    int(round(x2 * sx)), int(round(y2 * sy)),
                ]

    cfg["image_size"] = {"width": image_w, "height": image_h}
    return cfg, info


def clip_roi(roi: List[int], image_w: int, image_h: int) -> List[int]:
    """把 ROI 限制在图像范围内。"""
    x1, y1, x2, y2 = roi
    x1 = max(0, min(int(x1), image_w))
    y1 = max(0, min(int(y1), image_h))
    x2 = max(0, min(int(x2), image_w))
    y2 = max(0, min(int(y2), image_h))
    if x2 <= x1: x2 = x1 + 1
    if y2 <= y1: y2 = y1 + 1
    return [x1, y1, x2, y2]


def crop_roi(image_bgr: np.ndarray, roi: List[int]) -> np.ndarray:
    """从 BGR 图像中裁剪 ROI，自动 clip 边界。"""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = clip_roi(roi, w, h)
    return image_bgr[y1:y2, x1:x2].copy()
