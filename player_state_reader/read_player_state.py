"""
玩家 HP/MP 状态读取模块。

流程：
    截图 + player_config.json
    → 自动按图像分辨率缩放 ROI
    → 裁剪 hp_text_roi / mp_text_roi
    → OCR 识别 "当前/最大" 格式数字
    → 如果 OCR 失败，用血条/蓝条颜色比例兜底
    → 输出 player_state dict

用法：
    python player_state_reader/read_player_state.py \
        --image_path data/dnf-PIC/pic025.png \
        --config data/player/player_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 复用 skill_reader 的 ROI 工具
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skill_reader.roi_utils import crop_roi


# ============================================================
# 配置加载 + 缩放
# ============================================================
def load_player_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"player config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rescale_player_rois(cfg: dict, image_w: int, image_h: int) -> Tuple[dict, dict]:
    """按实际图像尺寸缩放 ROI。"""
    import copy
    cfg = copy.deepcopy(cfg)

    cfg_w = cfg.get("image_size", {}).get("width")
    cfg_h = cfg.get("image_size", {}).get("height")

    info = {"config_size": [cfg_w, cfg_h], "image_size": [image_w, image_h],
            "rescaled": False, "scale_x": 1.0, "scale_y": 1.0}

    if not cfg_w or not cfg_h:
        return cfg, info
    if cfg_w == image_w and cfg_h == image_h:
        return cfg, info

    sx = image_w / cfg_w
    sy = image_h / cfg_h
    info.update({"rescaled": True, "scale_x": round(sx, 4), "scale_y": round(sy, 4)})

    for key, roi in cfg.get("rois", {}).items():
        x1, y1, x2, y2 = roi
        cfg["rois"][key] = [
            int(round(x1 * sx)), int(round(y1 * sy)),
            int(round(x2 * sx)), int(round(y2 * sy)),
        ]

    return cfg, info


# ============================================================
# OCR 部分
# ============================================================
_OCR_INSTANCE = None


def _get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


# 字符纠错映射（该区域只有数字和斜杠）
_CHAR_FIX = str.maketrans("OoIlSBb", "0011588")

_HP_MP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


def ocr_hp_mp(crop_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
    """
    对 HP/MP 文字区域做 OCR。
    返回 (current, max) 或 (None, None)。
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None, None

    # 预处理：放大 3 倍 + 灰度 + 二值化
    h, w = crop_bgr.shape[:2]
    big = cv2.resize(crop_bgr, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)

    # 白色文字在彩色背景上，取亮像素
    _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

    # 转 BGR 给 OCR
    ocr_input = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    ocr = _get_ocr()
    try:
        result, _ = ocr(ocr_input)
    except Exception:
        return None, None

    if not result:
        return None, None

    # 拼接所有识别结果
    raw_text = " ".join(str(item[1]) for item in result if len(item) >= 2)

    # 字符纠错
    fixed = raw_text.translate(_CHAR_FIX)

    # 正则匹配
    m = _HP_MP_RE.search(fixed)
    if m:
        current = int(m.group(1))
        maximum = int(m.group(2))
        # 合理性校验：current <= max，max > 0
        if 0 <= current <= maximum and maximum > 0:
            return current, maximum

    return None, None


# ============================================================
# 血条 / 蓝条颜色比例估计
# ============================================================
def estimate_bar_ratio_hp(bar_crop_bgr: np.ndarray) -> Optional[float]:
    """通过红色/橙色像素估计 HP 血条填充比例。"""
    if bar_crop_bgr is None or bar_crop_bgr.size == 0:
        return None

    hsv = cv2.cvtColor(bar_crop_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    # 红色/橙色：H 0~20 或 160~180，S>60，V>80
    mask1 = cv2.inRange(hsv, np.array([0, 60, 80]), np.array([20, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 60, 80]), np.array([180, 255, 255]))
    mask = mask1 | mask2

    # 逐列统计：每列有多少红色像素
    col_sum = (mask > 0).sum(axis=0)  # shape (w,)
    # 认为一列有 >30% 的像素是红色就算填充
    threshold = h * 0.3
    filled_cols = (col_sum > threshold).astype(np.float32)

    if filled_cols.sum() == 0:
        return None

    # 找最右边的连续填充区域
    # 从左到右找第一个填充列到最后一个填充列
    first = np.argmax(filled_cols > 0)
    last = w - 1 - np.argmax(filled_cols[::-1] > 0)
    total_bar_width = w - first  # 从第一个填充列开始算总宽度

    if total_bar_width <= 0:
        return None

    filled_width = last - first + 1
    ratio = filled_width / total_bar_width
    return max(0.0, min(1.0, ratio))


def estimate_bar_ratio_mp(bar_crop_bgr: np.ndarray) -> Optional[float]:
    """通过蓝色像素估计 MP 蓝条填充比例。"""
    if bar_crop_bgr is None or bar_crop_bgr.size == 0:
        return None

    hsv = cv2.cvtColor(bar_crop_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    # 蓝色：H 100~130，S>50，V>60
    mask = cv2.inRange(hsv, np.array([100, 50, 60]), np.array([130, 255, 255]))

    col_sum = (mask > 0).sum(axis=0)
    threshold = h * 0.3
    filled_cols = (col_sum > threshold).astype(np.float32)

    if filled_cols.sum() == 0:
        return None

    first = np.argmax(filled_cols > 0)
    last = w - 1 - np.argmax(filled_cols[::-1] > 0)
    total_bar_width = w - first

    if total_bar_width <= 0:
        return None

    filled_width = last - first + 1
    ratio = filled_width / total_bar_width
    return max(0.0, min(1.0, ratio))


# ============================================================
# 状态分级
# ============================================================
def ratio_to_state(r: Optional[float]) -> str:
    if r is None:
        return "unknown"
    if r < 0.25:
        return "critical"
    if r < 0.5:
        return "low"
    if r < 0.75:
        return "medium"
    return "high"


# ============================================================
# 主入口
# ============================================================
def read_player_state(image_path: str, config_path: str = "data/player/player_config.json") -> dict:
    """
    读取玩家 HP/MP 状态。

    返回：
    {
        "hp": {"current": int|None, "max": int|None, "ratio": float|None, "state": str, "source": str},
        "mp": {"current": int|None, "max": int|None, "ratio": float|None, "state": str, "source": str},
        "summary": str
    }
    """
    img = cv2.imread(image_path)
    if img is None:
        return _unknown_state()

    H, W = img.shape[:2]
    cfg = load_player_config(config_path)
    cfg, _ = rescale_player_rois(cfg, W, H)
    rois = cfg["rois"]

    # --- HP ---
    hp_text_crop = crop_roi(img, rois["hp_text_roi"])
    hp_current, hp_max = ocr_hp_mp(hp_text_crop)

    if hp_current is not None and hp_max is not None:
        hp_ratio = round(hp_current / hp_max, 4)
        hp_source = "ocr"
    else:
        # fallback: 血条颜色比例
        hp_bar_crop = crop_roi(img, rois["hp_bar_roi"])
        hp_ratio = estimate_bar_ratio_hp(hp_bar_crop)
        if hp_ratio is not None:
            hp_ratio = round(hp_ratio, 4)
        hp_source = "bar_ratio"

    hp_state = ratio_to_state(hp_ratio)

    # --- MP ---
    mp_text_crop = crop_roi(img, rois["mp_text_roi"])
    mp_current, mp_max = ocr_hp_mp(mp_text_crop)

    if mp_current is not None and mp_max is not None:
        mp_ratio = round(mp_current / mp_max, 4)
        mp_source = "ocr"
    else:
        mp_bar_crop = crop_roi(img, rois["mp_bar_roi"])
        mp_ratio = estimate_bar_ratio_mp(mp_bar_crop)
        if mp_ratio is not None:
            mp_ratio = round(mp_ratio, 4)
        mp_source = "bar_ratio"

    mp_state = ratio_to_state(mp_ratio)

    # --- Summary ---
    summary = _build_summary(hp_current, hp_max, hp_ratio, hp_state,
                             mp_current, mp_max, mp_ratio, mp_state)

    return {
        "hp": {
            "current": hp_current,
            "max": hp_max,
            "ratio": hp_ratio,
            "state": hp_state,
            "source": hp_source,
        },
        "mp": {
            "current": mp_current,
            "max": mp_max,
            "ratio": mp_ratio,
            "state": mp_state,
            "source": mp_source,
        },
        "summary": summary,
    }


def _unknown_state() -> dict:
    return {
        "hp": {"current": None, "max": None, "ratio": None, "state": "unknown", "source": "unknown"},
        "mp": {"current": None, "max": None, "ratio": None, "state": "unknown", "source": "unknown"},
        "summary": "无法读取玩家状态。",
    }


def _build_summary(hp_cur, hp_max, hp_ratio, hp_state,
                   mp_cur, mp_max, mp_ratio, mp_state) -> str:
    parts = []

    # HP
    if hp_cur is not None and hp_max is not None:
        state_cn = {"critical": "血量极低", "low": "血量偏低",
                    "medium": "血量中等", "high": "血量充足"}.get(hp_state, "")
        parts.append(f"生命值 {hp_cur}/{hp_max}，{state_cn}")
    elif hp_ratio is not None:
        pct = int(hp_ratio * 100)
        state_cn = {"critical": "血量极低", "low": "血量偏低",
                    "medium": "血量中等", "high": "血量充足"}.get(hp_state, "")
        parts.append(f"血量约 {pct}%，{state_cn}")
    else:
        parts.append("血量未知")

    # MP
    if mp_cur is not None and mp_max is not None:
        state_cn = {"critical": "蓝量极低", "low": "蓝量偏低",
                    "medium": "蓝量中等", "high": "蓝量充足"}.get(mp_state, "")
        parts.append(f"魔法值 {mp_cur}/{mp_max}，{state_cn}")
    elif mp_ratio is not None:
        pct = int(mp_ratio * 100)
        state_cn = {"critical": "蓝量极低", "low": "蓝量偏低",
                    "medium": "蓝量中等", "high": "蓝量充足"}.get(mp_state, "")
        parts.append(f"蓝量约 {pct}%，{state_cn}")
    else:
        parts.append("蓝量未知")

    return "当前" + "；".join(parts) + "。"


# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser("Read player HP/MP state")
    p.add_argument("--image_path", "-i", required=True)
    p.add_argument("--config", default="data/player/player_config.json")
    p.add_argument("--output_path", "-o", default="")
    args = p.parse_args()

    result = read_player_state(args.image_path, args.config)

    print(json.dumps({"image_path": args.image_path, "player_state": result},
                     ensure_ascii=False, indent=2))

    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump({"image_path": args.image_path, "player_state": result},
                      f, ensure_ascii=False, indent=2)
        print(f"\n[done] saved -> {args.output_path}")


if __name__ == "__main__":
    main()
