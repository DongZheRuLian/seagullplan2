"""Read Honor of Kings screenshot state into a structured JSON.

This module is intentionally tool-centric. The central 7B/13B/31B model should
not be asked to infer every UI detail from pixels. This reader extracts the
observable state first:

* fixed UI OCR: time / score / gold where possible;
* fixed skill ROI cooldown status;
* colored HP bars from main view;
* optional detector boxes from GroundingDINO / DINOv2 output;
* optional match context and knowledge snippets maintained by the project.

Example:
    python3 -m honor_state_reader.read_honor_state \
      --image_path /path/to/screenshot.png \
      --output_dir outputs/honor_state_demo \
      --allow_ocr_fail

With detector output:
    python3 -m honor_state_reader.read_honor_state \
      --image_path /path/to/screenshot.png \
      --detections_json outputs/honor_detect/result.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT_DIR / "data" / "honor" / "honor_ui_config.json"


# ---------------------------------------------------------------------------
# Generic config / ROI helpers
# ---------------------------------------------------------------------------


def load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    return load_json(path)


def rescale_roi(roi: List[float], cfg_w: int, cfg_h: int, image_w: int, image_h: int) -> List[int]:
    x1, y1, x2, y2 = roi
    sx = image_w / cfg_w
    sy = image_h / cfg_h
    return [
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    ]


def clip_roi(roi: List[int], image_w: int, image_h: int) -> List[int]:
    x1, y1, x2, y2 = roi
    x1 = max(0, min(int(x1), image_w - 1))
    y1 = max(0, min(int(y1), image_h - 1))
    x2 = max(x1 + 1, min(int(x2), image_w))
    y2 = max(y1 + 1, min(int(y2), image_h))
    return [x1, y1, x2, y2]


def crop_roi(image_bgr: np.ndarray, roi: List[int]) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = clip_roi(roi, w, h)
    return image_bgr[y1:y2, x1:x2].copy()


def scaled_anchors(cfg: Dict[str, Any], image_w: int, image_h: int) -> Dict[str, List[int]]:
    cfg_size = cfg.get("image_size", {})
    cfg_w = int(cfg_size.get("width", image_w))
    cfg_h = int(cfg_size.get("height", image_h))
    return {
        k: rescale_roi(v, cfg_w, cfg_h, image_w, image_h)
        for k, v in cfg.get("anchors", {}).items()
    }


def scaled_skill_slots(cfg: Dict[str, Any], image_w: int, image_h: int) -> List[Dict[str, Any]]:
    cfg_size = cfg.get("image_size", {})
    cfg_w = int(cfg_size.get("width", image_w))
    cfg_h = int(cfg_size.get("height", image_h))
    out = []
    for slot in cfg.get("skill_slots", []):
        item = dict(slot)
        item["button_roi"] = rescale_roi(slot["button_roi"], cfg_w, cfg_h, image_w, image_h)
        if slot.get("number_roi"):
            item["number_roi"] = rescale_roi(slot["number_roi"], cfg_w, cfg_h, image_w, image_h)
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------


_OCR_INSTANCE = None


def _get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def ocr_text(crop_bgr: np.ndarray) -> Dict[str, Any]:
    """Run OCR on a UI crop. Returns raw text and a graceful error field."""
    if crop_bgr is None or crop_bgr.size == 0:
        return {"text": "", "raw": [], "error": "empty_crop"}

    h, w = crop_bgr.shape[:2]
    scale = 3 if max(h, w) < 220 else 2
    big = cv2.resize(crop_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    # Bright UI text works better after contrast stretching.
    gray = cv2.equalizeHist(gray)
    ocr_input = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    try:
        result, _ = _get_ocr()(ocr_input)
    except Exception as e:  # noqa: BLE001
        return {"text": "", "raw": [], "error": f"{type(e).__name__}: {e}"}
    if not result:
        return {"text": "", "raw": [], "error": ""}
    texts = [str(item[1]) for item in result if len(item) >= 2]
    return {"text": " ".join(texts), "raw": texts, "error": ""}


_TIME_RE = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{2})")
_SCORE_RE = re.compile(r"(\d{1,2})\s*(?:vs|VS|:|：)\s*(\d{1,2})")
_DIGIT_RE = re.compile(r"\d+")


def parse_time(text: str) -> Optional[str]:
    m = _TIME_RE.search(text or "")
    if not m:
        return None
    return f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"


def parse_score(text: str) -> Optional[Dict[str, int]]:
    m = _SCORE_RE.search(text or "")
    if not m:
        return None
    return {"ally": int(m.group(1)), "enemy": int(m.group(2))}


def parse_first_int(text: str) -> Optional[int]:
    m = _DIGIT_RE.search(text or "")
    return int(m.group(0)) if m else None


# ---------------------------------------------------------------------------
# Color / bar helpers
# ---------------------------------------------------------------------------


def hsv_mask(image_bgr: np.ndarray, ranges: Iterable[Tuple[List[int], List[int]]]) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
    return mask


def color_ranges(cfg: Dict[str, Any], kind: str) -> List[Tuple[List[int], List[int]]]:
    c = cfg.get("color_thresholds", {})
    if kind == "ally":
        return [
            (c.get("ally_hp_green_hsv", [[35, 60, 80], [90, 255, 255]])[0],
             c.get("ally_hp_green_hsv", [[35, 60, 80], [90, 255, 255]])[1]),
            (c.get("ally_hp_blue_hsv", [[95, 50, 70], [130, 255, 255]])[0],
             c.get("ally_hp_blue_hsv", [[95, 50, 70], [130, 255, 255]])[1]),
        ]
    return [
        (c.get("enemy_hp_red_hsv_1", [[0, 60, 70], [12, 255, 255]])[0],
         c.get("enemy_hp_red_hsv_1", [[0, 60, 70], [12, 255, 255]])[1]),
        (c.get("enemy_hp_red_hsv_2", [[165, 60, 70], [180, 255, 255]])[0],
         c.get("enemy_hp_red_hsv_2", [[165, 60, 70], [180, 255, 255]])[1]),
    ]


def estimate_bar_ratio_from_mask(mask: np.ndarray, min_col_ratio: float = 0.25) -> Optional[float]:
    if mask is None or mask.size == 0:
        return None
    h, w = mask.shape[:2]
    col_sum = (mask > 0).sum(axis=0)
    filled = col_sum > (h * min_col_ratio)
    if not filled.any():
        return None
    first = int(np.argmax(filled))
    last = int(w - 1 - np.argmax(filled[::-1]))
    if last <= first:
        return None
    return round(max(0.0, min(1.0, (last - first + 1) / max(1, w - first))), 4)


def detect_horizontal_bars(
    image_bgr: np.ndarray,
    cfg: Dict[str, Any],
    search_roi: List[int],
    side: str,
    min_area: int = 18,
) -> List[Dict[str, Any]]:
    crop = crop_roi(image_bgr, search_roi)
    x0, y0, _, _ = clip_roi(search_roi, image_bgr.shape[1], image_bgr.shape[0])
    mask = hsv_mask(crop, color_ranges(cfg, side))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area or w < 18 or h < 2 or w / max(h, 1) < 3:
            continue
        local_mask = mask[y:y + h, x:x + w]
        ratio = estimate_bar_ratio_from_mask(local_mask)
        bars.append(
            {
                "bbox_xyxy": [x0 + x, y0 + y, x0 + x + w, y0 + y + h],
                "side": side,
                "hp_ratio": ratio,
                "confidence": "medium",
            }
        )
    return sorted(bars, key=lambda b: (b["bbox_xyxy"][1], b["bbox_xyxy"][0]))


def classify_side_by_bar_above(
    image_bgr: np.ndarray,
    cfg: Dict[str, Any],
    bbox: List[float],
) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(4, x2 - x1)
    strip = [
        max(0, x1 - int(0.1 * bw)),
        max(0, y1 - 30),
        min(w, x2 + int(0.1 * bw)),
        min(h, y1 + 12),
    ]
    crop = crop_roi(image_bgr, strip)
    ally_pixels = int((hsv_mask(crop, color_ranges(cfg, "ally")) > 0).sum())
    enemy_pixels = int((hsv_mask(crop, color_ranges(cfg, "enemy")) > 0).sum())
    total = max(1, crop.shape[0] * crop.shape[1])
    if ally_pixels < total * 0.002 and enemy_pixels < total * 0.002:
        return {"side": "unknown", "source": "hp_bar_color", "confidence": "low"}
    if ally_pixels >= enemy_pixels * 1.25:
        return {"side": "ally", "source": "hp_bar_color", "confidence": "medium"}
    if enemy_pixels >= ally_pixels * 1.25:
        return {"side": "enemy", "source": "hp_bar_color", "confidence": "medium"}
    return {"side": "unknown", "source": "hp_bar_color", "confidence": "low"}


def distance_bucket(bbox: List[float], image_w: int, image_h: int, self_center_norm: List[float]) -> str:
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    sx = self_center_norm[0] * image_w
    sy = self_center_norm[1] * image_h
    dist = math.sqrt((cx - sx) ** 2 + (cy - sy) ** 2) / math.sqrt(image_w ** 2 + image_h ** 2)
    if dist < 0.16:
        return "near"
    if dist < 0.32:
        return "mid"
    return "far"


# ---------------------------------------------------------------------------
# Skill / UI reading
# ---------------------------------------------------------------------------


def read_skills(image_bgr: np.ndarray, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    from skill_reader.ocr_engine import ocr_number

    h, w = image_bgr.shape[:2]
    upper_limit = int(cfg.get("color_thresholds", {}).get("cooldown_digit_upper_limit", 120))
    skills = []
    for slot in scaled_skill_slots(cfg, w, h):
        crop = crop_roi(image_bgr, slot["button_roi"])
        cd_read = bool(slot.get("cooldown_reading", True))
        if not cd_read:
            status = "available"
            cooldown = 0
            ocr_raw = ""
            source = "default_no_cooldown"
        else:
            ocr_raw, ocr_clean, ocr_int = ocr_number(crop, upper_limit=upper_limit)
            status = "cooldown" if ocr_int is not None and ocr_int > 0 else "available"
            cooldown = int(ocr_int or 0)
            source = "ocr_digit" if ocr_int is not None else "ocr_no_digit"
        skills.append(
            {
                "slot_id": slot["slot_id"],
                "name": slot.get("name", slot["slot_id"]),
                "status": status,
                "cooldown_seconds": cooldown,
                "status_source": source,
                "ocr_raw": ocr_raw,
                "skill_type": slot.get("skill_type", []),
                "description": slot.get("description", ""),
                "usage": slot.get("usage", ""),
                "button_roi": slot["button_roi"],
            }
        )
    return skills


def read_fixed_ui(image_bgr: np.ndarray, cfg: Dict[str, Any], allow_ocr_fail: bool = True) -> Dict[str, Any]:
    h, w = image_bgr.shape[:2]
    anchors = scaled_anchors(cfg, w, h)
    readings: Dict[str, Any] = {"raw_ocr": {}}
    for key in ("score_time", "gold"):
        if key not in anchors:
            continue
        result = ocr_text(crop_roi(image_bgr, anchors[key]))
        readings["raw_ocr"][key] = result
        if result.get("error") and not allow_ocr_fail:
            raise RuntimeError(f"OCR failed for {key}: {result['error']}")

    score_time_text = readings["raw_ocr"].get("score_time", {}).get("text", "")
    gold_text = readings["raw_ocr"].get("gold", {}).get("text", "")
    readings["game_time"] = parse_time(score_time_text)
    readings["score"] = parse_score(score_time_text)
    readings["gold"] = parse_first_int(gold_text)
    return readings


# ---------------------------------------------------------------------------
# Detector fusion
# ---------------------------------------------------------------------------


def _iter_detection_items(detections: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    if "crop_results" in detections and isinstance(detections["crop_results"], list):
        for item in detections["crop_results"]:
            if item.get("bbox_xyxy"):
                yield item
    elif "detections" in detections and isinstance(detections["detections"], list):
        for item in detections["detections"]:
            if item.get("bbox_xyxy"):
                yield item
    elif isinstance(detections, list):
        for item in detections:
            if item.get("bbox_xyxy"):
                yield item


def load_detection_objects(
    detections_json: Optional[Path],
    image_bgr: np.ndarray,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if detections_json is None:
        return []
    data = load_json(detections_json)
    h, w = image_bgr.shape[:2]
    self_center = cfg.get("self_reference", {}).get("center_norm", [0.5, 0.53])
    objects = []
    for idx, item in enumerate(_iter_detection_items(data), start=1):
        bbox = [float(v) for v in item["bbox_xyxy"]]
        side_info = classify_side_by_bar_above(image_bgr, cfg, bbox)
        label = (
            item.get("decision")
            or item.get("groundingdino_label")
            or item.get("label")
            or "object"
        )
        obj_type = "character"
        label_l = str(label).lower()
        if "tower" in label_l or "turret" in label_l or "防御塔" in str(label):
            obj_type = "tower"
        elif "minion" in label_l or "兵" in str(label):
            obj_type = "minion"
        objects.append(
            {
                "object_id": f"det_{idx:03d}",
                "type": obj_type,
                "label": label,
                "bbox_xyxy": [round(v, 2) for v in bbox],
                "side": side_info["side"],
                "side_source": side_info["source"],
                "side_confidence": side_info["confidence"],
                "distance": distance_bucket(bbox, w, h, self_center),
                "detector_score": item.get("groundingdino_score", item.get("score")),
            }
        )
    return objects


# ---------------------------------------------------------------------------
# Hero visual RAG
# ---------------------------------------------------------------------------


def _norm_name(name: Any) -> str:
    return str(name or "").strip().lower().replace(" ", "").replace("_", "")


def hero_name_from_metadata(item: Dict[str, Any]) -> str:
    for key in ("hero_name", "hero", "name", "monster_name", "class_name", "label"):
        if item.get(key):
            return str(item[key])
    return "unknown"


def sample_path_from_metadata(item: Dict[str, Any]) -> str:
    for key in ("sample_path", "image_path", "path", "file"):
        if item.get(key):
            return str(item[key])
    return ""


def load_hero_metadata(metadata_path: Path) -> List[Dict[str, Any]]:
    data = load_json(metadata_path)
    if isinstance(data, dict):
        rows = data.get("items") or data.get("metadata") or data.get("gallery") or []
    else:
        rows = data
    if not isinstance(rows, list):
        raise ValueError(f"hero metadata should be a list or contain items list: {metadata_path}")

    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        item = dict(row)
        item.setdefault("id", idx)
        item["hero_name"] = hero_name_from_metadata(item)
        item["sample_path"] = sample_path_from_metadata(item)
        out.append(item)
    return out


def _names_from_match_context(match_context: Dict[str, Any], side: str) -> Set[str]:
    names: Set[str] = set()
    if side == "ally":
        for key in ("self_hero", "self"):
            if match_context.get(key):
                names.add(_norm_name(match_context[key]))
        for hero in match_context.get("ally_heroes", []) or []:
            names.add(_norm_name(hero))
    elif side == "enemy":
        for hero in match_context.get("enemy_heroes", []) or []:
            names.add(_norm_name(hero))
    return {n for n in names if n}


def _metadata_matches_scope(item: Dict[str, Any], scoped_names: Set[str]) -> bool:
    if not scoped_names:
        return True
    candidates = {_norm_name(hero_name_from_metadata(item))}
    aliases = item.get("aliases") or item.get("alias") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    for alias in aliases:
        candidates.add(_norm_name(alias))
    return bool(candidates & scoped_names)


def expand_bbox(bbox: Sequence[float], image_w: int, image_h: int, margin_ratio: float = 0.08) -> List[int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    margin = max(bw, bh) * margin_ratio
    return clip_roi(
        [
            int(round(x1 - margin)),
            int(round(y1 - margin)),
            int(round(x2 + margin)),
            int(round(y2 + margin)),
        ],
        image_w,
        image_h,
    )


def search_hero_gallery(
    index: Any,
    metadata: List[Dict[str, Any]],
    query_embedding: np.ndarray,
    top_k: int,
    scoped_names: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    if query_embedding.ndim == 1:
        query_embedding = query_embedding[None, :]
    if index.ntotal <= 0:
        return []

    raw_n = min(index.ntotal, max(top_k * 20, top_k))
    scores, idxs = index.search(query_embedding.astype(np.float32), raw_n)
    seen: Dict[str, Dict[str, Any]] = {}
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        item = metadata[int(idx)]
        if scoped_names and not _metadata_matches_scope(item, scoped_names):
            continue
        hero_name = hero_name_from_metadata(item)
        key = _norm_name(hero_name)
        if not key:
            continue
        prev = seen.get(key)
        if prev is None or float(score) > float(prev["score"]):
            seen[key] = {
                "hero_name": hero_name,
                "score": round(float(score), 6),
                "sample_path": sample_path_from_metadata(item),
                "metadata_id": item.get("id", int(idx)),
            }
    return sorted(seen.values(), key=lambda x: -float(x["score"]))[:top_k]


def hero_confidence(topk: List[Dict[str, Any]]) -> str:
    if not topk:
        return "uncertain"
    top1 = float(topk[0].get("score", 0.0))
    top2 = float(topk[1].get("score", 0.0)) if len(topk) > 1 else 0.0
    margin = top1 - top2
    if top1 >= 0.72 and margin >= 0.04:
        return "high"
    if top1 >= 0.58 and margin >= 0.02:
        return "medium"
    if top1 >= 0.45:
        return "low"
    return "uncertain"


def recognize_heroes_for_objects(
    image_bgr: np.ndarray,
    objects: List[Dict[str, Any]],
    hero_index_path: Optional[Path],
    hero_metadata_path: Optional[Path],
    match_context: Dict[str, Any],
    model_name: str = "facebook/dinov2-small",
    top_k: int = 3,
    cpu_only: bool = False,
) -> List[Dict[str, Any]]:
    if not hero_index_path and not hero_metadata_path:
        return objects
    if not hero_index_path or not hero_metadata_path:
        raise ValueError("--hero_index_path and --hero_metadata_path must be provided together")

    eligible = [
        (idx, obj)
        for idx, obj in enumerate(objects)
        if obj.get("type") == "character" and str(obj.get("object_id", "")).startswith("det_")
    ]
    if not eligible:
        return objects

    from PIL import Image
    from rag.visual_rag import DinoV2Encoder, load_faiss_index, select_device

    metadata = load_hero_metadata(hero_metadata_path)
    index = load_faiss_index(str(hero_index_path))
    if index.ntotal > len(metadata):
        raise ValueError(
            f"hero index has {index.ntotal} vectors but metadata only has {len(metadata)} rows"
        )

    h, w = image_bgr.shape[:2]
    crops = []
    for _, obj in eligible:
        crop = crop_roi(image_bgr, expand_bbox(obj["bbox_xyxy"], w, h))
        crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

    device = select_device(cpu_only=cpu_only)
    encoder = DinoV2Encoder(model_name=model_name, device=device)
    embeddings = encoder.encode_images(crops)

    enriched = [dict(obj) for obj in objects]
    for emb_idx, (obj_idx, obj) in enumerate(eligible):
        scoped_names = _names_from_match_context(match_context, obj.get("side", "unknown"))
        topk = search_hero_gallery(index, metadata, embeddings[emb_idx], top_k, scoped_names)
        scope = obj.get("side", "unknown") if scoped_names else "global"
        if not topk and scoped_names:
            topk = search_hero_gallery(index, metadata, embeddings[emb_idx], top_k, None)
            scope = "global_fallback"

        confidence = hero_confidence(topk)
        hero_name = topk[0]["hero_name"] if topk and confidence != "uncertain" else None
        recognition = {
            "name": hero_name,
            "confidence": confidence,
            "source": "dinov2_visual_rag",
            "candidate_scope": scope,
            "topk": topk,
        }
        enriched[obj_idx]["hero_recognition"] = recognition
        enriched[obj_idx]["hero_name"] = hero_name
        if hero_name:
            enriched[obj_idx]["identity_label"] = hero_name
    return enriched


def build_bar_objects(image_bgr: np.ndarray, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    anchors = scaled_anchors(cfg, w, h)
    main_roi = anchors.get("main_view", [0, 0, w, h])
    bars = []
    for side in ("ally", "enemy"):
        bars.extend(detect_horizontal_bars(image_bgr, cfg, main_roi, side))
    self_center = cfg.get("self_reference", {}).get("center_norm", [0.5, 0.53])
    objects = []
    for idx, bar in enumerate(bars, start=1):
        bbox = bar["bbox_xyxy"]
        # Expand a small proxy box under the bar so downstream has a spatial object.
        x1, y1, x2, y2 = bbox
        proxy = [x1, y1, x2, min(h, y2 + 60)]
        objects.append(
            {
                "object_id": f"bar_{idx:03d}",
                "type": "hp_bar_proxy",
                "label": f"{bar['side']}_hp_bar",
                "bbox_xyxy": proxy,
                "side": bar["side"],
                "side_source": "main_view_hp_bar_color",
                "side_confidence": bar["confidence"],
                "hp_ratio": bar["hp_ratio"],
                "distance": distance_bucket(proxy, w, h, self_center),
            }
        )
    return objects


def summarize_objects(objects: List[Dict[str, Any]]) -> Dict[str, Any]:
    allies = [o for o in objects if o.get("side") == "ally"]
    enemies = [o for o in objects if o.get("side") == "enemy"]
    towers = [o for o in objects if o.get("type") == "tower" or "tower" in str(o.get("label", "")).lower()]
    nearby_allies = [o for o in allies if o.get("distance") in ("near", "mid")]
    nearby_enemies = [o for o in enemies if o.get("distance") in ("near", "mid")]
    return {
        "nearby_ally_count": len(nearby_allies),
        "nearby_enemy_count": len(nearby_enemies),
        "main_view_enemy_count": len(enemies),
        "main_view_ally_count": len(allies),
        "objectives": towers[:5],
        "objects": objects,
    }


# ---------------------------------------------------------------------------
# Knowledge loading
# ---------------------------------------------------------------------------


def select_hero_knowledge(match_context: Dict[str, Any], hero_kb: Dict[str, Any]) -> Dict[str, Any]:
    if not hero_kb:
        return {}
    self_hero = match_context.get("self_hero") or match_context.get("self")
    enemy_heroes = match_context.get("enemy_heroes", [])
    ally_heroes = match_context.get("ally_heroes", [])
    out = {}
    if self_hero and self_hero in hero_kb:
        out["self_hero"] = hero_kb[self_hero]
    out["enemy_heroes"] = {h: hero_kb[h] for h in enemy_heroes if h in hero_kb}
    out["ally_heroes"] = {h: hero_kb[h] for h in ally_heroes if h in hero_kb}
    return out


def load_self_skill_override(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    data = load_json(path)
    if isinstance(data, dict):
        return data
    return {}


def merge_skill_knowledge(skills: List[Dict[str, Any]], override: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not override:
        return skills
    by_slot = override.get("skills", override)
    merged = []
    for s in skills:
        extra = by_slot.get(s["slot_id"], {}) if isinstance(by_slot, dict) else {}
        item = dict(s)
        if isinstance(extra, dict):
            for key in ("name", "skill_type", "description", "usage", "counter_usage", "keep_for"):
                if extra.get(key):
                    item[key] = extra[key]
        merged.append(item)
    return merged


# ---------------------------------------------------------------------------
# Tactical candidates
# ---------------------------------------------------------------------------


def infer_candidate_actions(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    objects = state.get("visual_objects", {})
    skills = state.get("self_state", {}).get("skills", [])
    enemies = objects.get("main_view_enemy_count", 0) or 0
    allies = objects.get("nearby_ally_count", 0) or 0
    nearby_enemies = objects.get("nearby_enemy_count", 0) or 0
    objectives = objects.get("objectives", [])
    escape_ready = any(
        s.get("status") == "available"
        and any(t in s.get("skill_type", []) for t in ("summoner", "survival_or_engage", "位移", "闪避"))
        for s in skills
    )

    candidates: List[Dict[str, Any]] = []
    if objectives:
        candidates.append(
            {
                "task": "can_push_tower",
                "priority": "high",
                "why": "main-view objective / tower-like target detected",
            }
        )
    if nearby_enemies > 0:
        candidates.append(
            {
                "task": "should_chase_or_trade",
                "priority": "medium",
                "why": "enemy object visible near current player area",
            }
        )
    if enemies > allies + 1 or (nearby_enemies and not escape_ready):
        candidates.append(
            {
                "task": "should_retreat",
                "priority": "high",
                "why": "enemy pressure is higher than nearby ally support or escape not ready",
            }
        )
    if not candidates:
        candidates.append(
            {
                "task": "general_tactical_analysis",
                "priority": "medium",
                "why": "no dominant object detected; ask central model for conservative next action",
            }
        )
    return candidates


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def read_honor_state(
    image_path: Path,
    config_path: Path = DEFAULT_CONFIG,
    detections_json: Optional[Path] = None,
    hero_index_path: Optional[Path] = None,
    hero_metadata_path: Optional[Path] = None,
    match_context_json: Optional[Path] = None,
    hero_kb_json: Optional[Path] = None,
    item_kb_json: Optional[Path] = None,
    self_skill_json: Optional[Path] = None,
    hero_model_name: str = "facebook/dinov2-small",
    hero_top_k: int = 3,
    cpu_only: bool = False,
    allow_ocr_fail: bool = True,
) -> Dict[str, Any]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {image_path}")
    h, w = image_bgr.shape[:2]
    cfg = load_config(config_path)

    match_context = load_json(match_context_json) if match_context_json else {}
    hero_kb = load_json(hero_kb_json) if hero_kb_json else {}
    item_kb = load_json(item_kb_json) if item_kb_json else {}
    self_skill_override = load_self_skill_override(self_skill_json)

    ui = read_fixed_ui(image_bgr, cfg, allow_ocr_fail=allow_ocr_fail)
    skills = read_skills(image_bgr, cfg)
    skills = merge_skill_knowledge(skills, self_skill_override)

    detected_objects = load_detection_objects(detections_json, image_bgr, cfg)
    detected_objects = recognize_heroes_for_objects(
        image_bgr=image_bgr,
        objects=detected_objects,
        hero_index_path=hero_index_path,
        hero_metadata_path=hero_metadata_path,
        match_context=match_context,
        model_name=hero_model_name,
        top_k=hero_top_k,
        cpu_only=cpu_only,
    )
    # Always add lightweight HP-bar proxies so the state reader works before
    # the detector is wired into the Honor demo.
    bar_objects = build_bar_objects(image_bgr, cfg)
    all_objects = detected_objects + bar_objects
    visual_objects = summarize_objects(all_objects)

    retrieved_knowledge = {
        "hero_knowledge": select_hero_knowledge(match_context, hero_kb),
        "item_knowledge": item_kb,
        "self_skill_knowledge_source": str(self_skill_json) if self_skill_json else None,
    }

    state: Dict[str, Any] = {
        "image_path": str(image_path),
        "image_size": {"width": w, "height": h},
        "match_context": match_context,
        "ui_reading": ui,
        "self_state": {
            "role": match_context.get("self_role") or match_context.get("self_hero") or cfg.get("self_reference", {}).get("role_default", "unknown"),
            "skills": skills,
        },
        "visual_objects": visual_objects,
        "minimap_observation": {
            "source": "not_implemented_precise_minimap_parser",
            "note": "Use match-context hero list plus a future minimap icon tracker for exact visible enemy identities.",
        },
        "retrieved_knowledge": retrieved_knowledge,
        "candidate_actions": [],
    }
    state["candidate_actions"] = infer_candidate_actions(state)
    return state


def save_debug_rois(image_bgr: np.ndarray, cfg: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_bgr.shape[:2]
    for name, roi in scaled_anchors(cfg, w, h).items():
        cv2.imwrite(str(output_dir / f"anchor_{name}.png"), crop_roi(image_bgr, roi))
    for slot in scaled_skill_slots(cfg, w, h):
        cv2.imwrite(str(output_dir / f"skill_{slot['slot_id']}.png"), crop_roi(image_bgr, slot["button_roi"]))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Read Honor of Kings screenshot state")
    p.add_argument("--image_path", type=Path, required=True)
    p.add_argument("--config_path", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--detections_json", type=Path, default=None)
    p.add_argument("--hero_index_path", type=Path, default=None)
    p.add_argument("--hero_metadata_path", type=Path, default=None)
    p.add_argument("--hero_model_name", type=str, default="facebook/dinov2-small")
    p.add_argument("--hero_top_k", type=int, default=3)
    p.add_argument("--cpu_only", action="store_true")
    p.add_argument("--match_context_json", type=Path, default=None)
    p.add_argument("--hero_kb_json", type=Path, default=None)
    p.add_argument("--item_kb_json", type=Path, default=None)
    p.add_argument("--self_skill_json", type=Path, default=None)
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--output_json", type=Path, default=None)
    p.add_argument("--allow_ocr_fail", action="store_true")
    p.add_argument("--save_debug_rois", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        stem = args.image_path.stem
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = ROOT_DIR / "outputs" / f"honor_state_{stem}_{ts}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or (args.output_dir / "honor_state.json")

    state = read_honor_state(
        image_path=args.image_path,
        config_path=args.config_path,
        detections_json=args.detections_json,
        hero_index_path=args.hero_index_path,
        hero_metadata_path=args.hero_metadata_path,
        match_context_json=args.match_context_json,
        hero_kb_json=args.hero_kb_json,
        item_kb_json=args.item_kb_json,
        self_skill_json=args.self_skill_json,
        hero_model_name=args.hero_model_name,
        hero_top_k=args.hero_top_k,
        cpu_only=args.cpu_only,
        allow_ocr_fail=args.allow_ocr_fail,
    )
    output_json.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_debug_rois:
        img = cv2.imread(str(args.image_path))
        cfg = load_config(args.config_path)
        save_debug_rois(img, cfg, args.output_dir / "debug_rois")

    print(json.dumps({
        "output_json": str(output_json),
        "image_size": state["image_size"],
        "game_time": state["ui_reading"].get("game_time"),
        "score": state["ui_reading"].get("score"),
        "skills": [
            {"slot": s["slot_id"], "status": s["status"], "cd": s["cooldown_seconds"]}
            for s in state["self_state"]["skills"]
        ],
        "object_summary": {
            "ally": state["visual_objects"].get("main_view_ally_count"),
            "enemy": state["visual_objects"].get("main_view_enemy_count"),
            "nearby_ally": state["visual_objects"].get("nearby_ally_count"),
            "nearby_enemy": state["visual_objects"].get("nearby_enemy_count"),
        },
        "candidate_actions": state["candidate_actions"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
