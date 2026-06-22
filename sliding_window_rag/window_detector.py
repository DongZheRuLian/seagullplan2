"""
滑窗检测器：替代 GroundingDINO，不依赖任何文本 prompt。

原理：
    DNF 游戏截图中怪物出现在固定的"场景区域"（排除 UI 区域）。
    对场景区域做多尺度滑窗裁剪，生成候选 crop，
    然后用 DINOv2 + FAISS 判断每个 crop 是否是已知怪物。

优势：
    - 不依赖 GroundingDINO，不需要 text prompt
    - 对任何外观风格的怪物都能召回（只要图库里有样本）
    - 只需要 DINOv2 + FAISS（已有组件）

流程：
    1. 定义场景区域（排除 UI）
    2. 在场景区域内做多尺度滑窗
    3. 每个窗口用 DINOv2 编码 + FAISS 检索
    4. 只保留 top1_score > min_score 的窗口（低分 = 背景，丢弃）
    5. NMS 去重
    6. 输出与 detect_and_retrieve_demo.py 相同格式的 result
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image


@dataclass
class WindowConfig:
    """滑窗参数配置"""
    # 场景区域（归一化坐标），排除四周 UI
    scene_x1: float = 0.05   # 左边界（留一点避免最左侧 UI）
    scene_y1: float = 0.12   # 顶部（排除状态栏/Boss血条）
    scene_x2: float = 0.72   # 右边界（排除右侧技能栏）
    scene_y2: float = 0.82   # 底部（排除底部技能栏）

    # 滑窗尺寸（相对于图像短边的比例）
    # 多尺度：小窗口捕捉小怪，大窗口捕捉大怪/怪群
    window_scales: Tuple[float, ...] = (0.15, 0.25)

    # 滑窗步进（相对于窗口尺寸的比例，越小越密集，召回越高但越慢）
    stride_ratio: float = 0.7

    # 过滤阈值：DINOv2 匹配分数低于此值的窗口视为背景，直接丢弃
    bg_score_threshold: float = 0.45

    # NMS IoU 阈值
    nms_iou: float = 0.4


def generate_windows(
    image_w: int,
    image_h: int,
    config: WindowConfig,
) -> List[List[int]]:
    """
    在场景区域内生成多尺度滑窗坐标。

    返回：List of [x1, y1, x2, y2]（像素坐标）
    """
    # 场景区域像素坐标
    sx1 = int(config.scene_x1 * image_w)
    sy1 = int(config.scene_y1 * image_h)
    sx2 = int(config.scene_x2 * image_w)
    sy2 = int(config.scene_y2 * image_h)

    short_side = min(image_w, image_h)
    windows = []

    for scale in config.window_scales:
        win_size = int(short_side * scale)
        stride = max(1, int(win_size * config.stride_ratio))

        # 在场景区域内滑动
        y = sy1
        while y + win_size <= sy2:
            x = sx1
            while x + win_size <= sx2:
                windows.append([x, y, x + win_size, y + win_size])
                x += stride
            y += stride

    return windows


def filter_by_score(
    windows: List[List[int]],
    scores: np.ndarray,
    threshold: float,
) -> Tuple[List[List[int]], np.ndarray, List[int]]:
    """
    根据 DINOv2 匹配分数过滤掉背景窗口。

    返回：(保留的窗口, 保留的分数, 原始索引)
    """
    keep_windows = []
    keep_scores = []
    keep_indices = []

    for i, (win, score) in enumerate(zip(windows, scores)):
        if score >= threshold:
            keep_windows.append(win)
            keep_scores.append(score)
            keep_indices.append(i)

    return keep_windows, np.array(keep_scores, dtype=np.float32), keep_indices


def nms_windows(
    windows: List[List[int]],
    scores: np.ndarray,
    iou_threshold: float = 0.4,
) -> List[int]:
    """
    对保留的窗口做 NMS，避免同一只怪被多个窗口重复覆盖。
    返回保留的索引。
    """
    if len(windows) == 0:
        return []

    boxes = np.array(windows, dtype=np.float32)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)

        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return keep
