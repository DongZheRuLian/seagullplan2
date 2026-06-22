"""
OCR 引擎封装（rapidocr-onnxruntime）

策略：
- 输入：整个 button_roi（不再切 number_roi）
- 先用颜色掩码把冷却数字（DNF 手游中通常是亮黄色/金色）抠出来
- 再放大、二值化、喂 OCR
- 输出：(ocr_raw, ocr_clean, accepted_int_or_None)

如果按钮颜色掩码失败（图像变化大），fallback 用普通灰度二值化再 OCR。
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

import cv2
import numpy as np


_OCR_INSTANCE = None


def _get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


# ----------------------------------------------------------------------
# 预处理：3 种候选图
# ----------------------------------------------------------------------
def _make_yellow_mask(bgr: np.ndarray) -> np.ndarray:
    """
    抠出"亮黄色 / 金色"像素（DNF 冷却数字常见配色）。
    返回二值图（255=数字，0=背景），方便丢给 OCR。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 黄色：H 大约 15~45（OpenCV HSV 范围 0~180）
    lower = np.array([15, 80, 130], dtype=np.uint8)
    upper = np.array([45, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    # 形态学操作：去小噪点 + 让数字笔画连起来
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _make_white_mask(bgr: np.ndarray) -> np.ndarray:
    """抠出亮白色像素（如果数字是白色描边）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 白色：S 低 + V 高
    lower = np.array([0, 0, 200], dtype=np.uint8)
    upper = np.array([180, 50, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def _binary_to_ocr_input(bin_img: np.ndarray, upscale: int = 3) -> np.ndarray:
    """
    输入二值图（255=前景=字，0=背景）。
    放大 + 反色（OCR 喜欢"白底黑字"）+ 转 BGR 三通道。
    """
    h, w = bin_img.shape[:2]
    big = cv2.resize(bin_img, (w * upscale, h * upscale),
                     interpolation=cv2.INTER_CUBIC)
    # OCR 喜欢白底黑字
    inv = cv2.bitwise_not(big)
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)


def _otsu_to_ocr_input(bgr: np.ndarray, upscale: int = 3) -> np.ndarray:
    """fallback 方案：直接灰度 + Otsu 二值化。"""
    h, w = bgr.shape[:2]
    big = cv2.resize(bgr, (w * upscale, h * upscale),
                     interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 白底黑字
    white_ratio = (bin_img > 127).sum() / bin_img.size
    if white_ratio < 0.5:
        bin_img = cv2.bitwise_not(bin_img)
    return cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)


# ----------------------------------------------------------------------
# OCR 主入口
# ----------------------------------------------------------------------
_DIGITS_RE = re.compile(r"\d+")


def _run_ocr_on(img_bgr: np.ndarray) -> Tuple[str, list]:
    """跑一次 OCR，返回 (raw_concat, raw_text_list)"""
    ocr = _get_ocr()
    try:
        result, _ = ocr(img_bgr)
    except Exception as e:
        return (f"<ocr_error:{e}>", [])
    if not result:
        return ("", [])
    raw_texts = [str(item[1]) for item in result if len(item) >= 2]
    return (" | ".join(raw_texts), raw_texts)


def ocr_number(button_crop_bgr: np.ndarray,
               upper_limit: int = 60
               ) -> Tuple[str, str, Optional[int]]:
    """
    输入整个 button_roi 的 BGR 小图。
    返回 (ocr_raw_concat, ocr_clean_digits, accepted_int_or_None)

    策略（严格保守版，宁可漏判也不要误报）：
        1. 黄色掩码：DNF 冷却数字通常是金黄色 + 黄色像素必须达到一定比例
        2. 白色掩码：备选（数字带白色描边的情况）
        ❌ 不再做 Otsu 兜底——它会把按键字母 'S/I/O' 误读成 '5/1/0'

    设计哲学：DNF 冷却中按钮被半透明蒙版盖住 + 中央有金黄数字。
        没有黄色像素   = 按钮可用，没冷却数字
        有黄色像素     = 可能有冷却数字（但也可能是按键字母 H）
                         → OCR 读到合法数字才接受
    """
    if button_crop_bgr is None or button_crop_bgr.size == 0:
        return ("", "", None)

    debug_raw_parts = []

    # 候选 1: yellow mask
    yellow_mask = _make_yellow_mask(button_crop_bgr)
    yellow_ratio = (yellow_mask > 127).sum() / yellow_mask.size
    debug_raw_parts.append(f"yratio:{yellow_ratio:.3f}")

    if yellow_ratio > 0.01:  # 阈值收紧到 1%（之前 0.5%）
        candidate = _binary_to_ocr_input(yellow_mask)
        raw, _ = _run_ocr_on(candidate)
        debug_raw_parts.append(f"yellow:{raw or '∅'}")
        # 黄色掩码也加保险：OCR 文本含字母（按键提示 H/F/S 等）就放弃
        if raw and not _has_letters(raw):
            accepted = _pick_digit(raw, upper_limit)
            if accepted is not None:
                return (" || ".join(debug_raw_parts), str(accepted), accepted)

    # 候选 2: white mask（仅做备选，黄色优先；阈值更严，避免按键字母干扰）
    white_mask = _make_white_mask(button_crop_bgr)
    white_ratio = (white_mask > 127).sum() / white_mask.size
    debug_raw_parts.append(f"wratio:{white_ratio:.3f}")
    if white_ratio > 0.05:
        candidate = _binary_to_ocr_input(white_mask)
        raw, _ = _run_ocr_on(candidate)
        debug_raw_parts.append(f"white:{raw or '∅'}")
        # 白色掩码额外保险：OCR 文本必须是纯数字（没字母），否则不接受
        if raw and raw.strip() and not _has_letters(raw):
            accepted = _pick_digit(raw, upper_limit)
            if accepted is not None:
                return (" || ".join(debug_raw_parts), str(accepted), accepted)

    return (" || ".join(debug_raw_parts), "", None)


_LETTER_RE = re.compile(r"[A-Za-z]")


def _has_letters(text: str) -> bool:
    """判断文本里是否含字母（按键字母 H/F/S/K 等会污染识别）"""
    return bool(_LETTER_RE.search(text))


def _pick_digit(raw_text: str, upper_limit: int) -> Optional[int]:
    """从一段 OCR 原始文本里挑出最合理的数字（0~upper_limit）。"""
    if not raw_text:
        return None
    digits = _DIGITS_RE.findall(raw_text)
    candidates = []
    for d in digits:
        try:
            v = int(d)
        except Exception:
            continue
        if 0 <= v <= upper_limit:
            candidates.append(v)
    if not candidates:
        return None
    # 多个数字时取最大值（冷却秒数往往是两位数，比误识的小角标大）
    return max(candidates)
