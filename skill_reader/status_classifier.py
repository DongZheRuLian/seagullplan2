"""
图像规则判断技能状态：
- 主判据：number_roi 中"亮像素占比"
  原理：DNF 手游冷却中按钮中央会显示明显的白色/浅色冷却数字，
       数字像素在灰度上是高亮（>200），而图标本身的 RGB 没那么亮。
- 阈值：bright_ratio > 0.10 → cooldown
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_bright_ratio(number_crop_bgr: np.ndarray,
                         brightness_threshold: int = 200) -> float:
    """
    返回 number_roi 区域内"亮像素占比"（0~1）。
    """
    if number_crop_bgr is None or number_crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(number_crop_bgr, cv2.COLOR_BGR2GRAY)
    bright = (gray > brightness_threshold).sum()
    total = gray.size
    return float(bright) / float(total) if total > 0 else 0.0


def classify_skill_status(number_crop_bgr: np.ndarray,
                          bright_threshold: float = 0.10
                          ) -> Tuple[str, dict]:
    """
    返回 ("available" | "cooldown", features_dict)
    features_dict 用于 debug：包含 bright_ratio 等中间值。
    """
    br = compute_bright_ratio(number_crop_bgr)
    decision = "cooldown" if br > bright_threshold else "available"
    features = {
        "bright_ratio": round(br, 4),
        "bright_threshold": bright_threshold,
        "rule_decision": decision,
    }
    return decision, features
