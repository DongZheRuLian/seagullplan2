"""
Visual RAG 公共工具模块
- DINOv2 视觉编码器（HuggingFace transformers）
- FAISS 索引的构建/加载/检索
- 一些辅助函数：设备选择、NMS、按类别去重的 Top-k

第一版只保证 CPU 跑通；GPU/MPS 检测做了简单兼容。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


# ----------------------------------------------------------------------------
# 设备选择
# ----------------------------------------------------------------------------
def select_device(cpu_only: bool = False) -> str:
    """优先级：cpu_only -> cpu；否则 cuda > mps > cpu"""
    if cpu_only:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# DINOv2 视觉编码器
# ----------------------------------------------------------------------------
class DinoV2Encoder:
    """
    使用 HuggingFace transformers 加载 facebook/dinov2-* 模型。
    提供单张/批量图片到 L2-normalized embedding 的封装。
    """

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str = "cpu"):
        # 延迟 import，避免没装 transformers 时直接报错
        from transformers import AutoImageProcessor, AutoModel

        self.model_name = model_name
        self.device = device
        print(f"[DinoV2Encoder] loading {model_name} on {device} ...")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

        # 探测一下输出维度
        with torch.no_grad():
            dummy = Image.new("RGB", (224, 224), (128, 128, 128))
            inputs = self.processor(images=dummy, return_tensors="pt").to(device)
            outputs = self.model(**inputs)
            self.embedding_dim = outputs.last_hidden_state.shape[-1]
        print(f"[DinoV2Encoder] embedding_dim = {self.embedding_dim}")

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """单张 PIL.Image -> (D,) float32, L2 normalized"""
        return self.encode_images([image])[0]

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """批量 PIL.Image -> (N, D) float32, L2 normalized"""
        if len(images) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        # 使用 CLS token (last_hidden_state[:, 0, :])
        embeddings = outputs.last_hidden_state[:, 0, :]
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
        return embeddings.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_image_path(self, image_path: str) -> np.ndarray:
        with Image.open(image_path) as img:
            return self.encode_image(img)


# ----------------------------------------------------------------------------
# FAISS 索引：构建 / 保存 / 加载 / 检索
# ----------------------------------------------------------------------------
@dataclass
class GalleryItem:
    id: int
    monster_name: str
    image_path: str


def build_faiss_index(embeddings: np.ndarray):
    """构建 IndexFlatIP (cosine similarity，要求 embeddings 已 L2 normalized)"""
    import faiss

    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape {embeddings.shape}")
    embeddings = embeddings.astype(np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_faiss_index(index, index_path: str):
    import faiss

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)


def load_faiss_index(index_path: str):
    import faiss

    return faiss.read_index(index_path)


def save_metadata(items: List[GalleryItem], metadata_path: str):
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    data = [
        {"id": it.id, "monster_name": it.monster_name, "image_path": it.image_path}
        for it in items
    ]
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_metadata(metadata_path: str) -> List[GalleryItem]:
    with open(metadata_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        GalleryItem(id=d["id"], monster_name=d["monster_name"], image_path=d["image_path"])
        for d in data
    ]


# ----------------------------------------------------------------------------
# 检索：从 FAISS 取 raw Top-N，再按类别去重，返回类别级 Top-k
# ----------------------------------------------------------------------------
def search_topk_by_class(
    index,
    metadata: List[GalleryItem],
    query_embedding: np.ndarray,
    top_k: int = 3,
    raw_multiplier: int = 5,
) -> List[dict]:
    """
    返回类别级别 Top-k：
    [
      {"monster_name": "niutouguai", "score": 0.82, "sample_path": "..."},
      ...
    ]
    实现：先取 raw Top-N（N = top_k * raw_multiplier，但不超过库大小），
    然后每个类别只保留分数最高的一个 sample，最后截断到 top_k。
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding[None, :]
    query_embedding = query_embedding.astype(np.float32)

    raw_n = min(top_k * raw_multiplier, index.ntotal)
    if raw_n <= 0:
        return []

    scores, idxs = index.search(query_embedding, raw_n)
    scores = scores[0]
    idxs = idxs[0]

    seen = {}
    for score, idx in zip(scores, idxs):
        if idx < 0:
            continue
        item = metadata[idx]
        cls = item.monster_name
        if cls not in seen or float(score) > seen[cls]["score"]:
            seen[cls] = {
                "monster_name": cls,
                "score": float(score),
                "sample_path": item.image_path,
            }

    results = sorted(seen.values(), key=lambda x: -x["score"])
    return results[:top_k]


# ----------------------------------------------------------------------------
# class-agnostic NMS（用于 GroundingDINO 输出的重复框去重）
# ----------------------------------------------------------------------------
def class_agnostic_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
) -> List[int]:
    """
    输入：
        boxes_xyxy: (N, 4)  绝对像素坐标
        scores:     (N,)
    返回：
        被保留的索引列表（按 score 从高到低）
    """
    if len(boxes_xyxy) == 0:
        return []
    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    order = scores.argsort()[::-1]  # 高到低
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


# ----------------------------------------------------------------------------
# 加权投票聚合多个 crop 的检索结果
# ----------------------------------------------------------------------------
def aggregate_crop_decisions(
    crop_decisions: List[dict],
) -> dict:
    """
    输入示例：
    [
      {"decision": "niutouguai", "top1_score": 0.82},
      {"decision": "niutouguai", "top1_score": 0.79},
      {"decision": "uncertain",  "top1_score": 0.55},
      ...
    ]
    返回：
    {
      "monster_name": "niutouguai" | None,
      "confidence":  "high" | "medium" | "low" | "uncertain",
      "valid_count":     int,
      "uncertain_count": int,
      "vote_detail":     {cls: weighted_score, ...}
    }
    """
    valid = [c for c in crop_decisions if c["decision"] != "uncertain"]
    uncertain_count = len(crop_decisions) - len(valid)

    if not valid:
        return {
            "monster_name": None,
            "confidence": "uncertain",
            "valid_count": 0,
            "uncertain_count": uncertain_count,
            "vote_detail": {},
        }

    vote = {}
    for c in valid:
        cls = c["decision"]
        vote[cls] = vote.get(cls, 0.0) + float(c["top1_score"])

    monster_name = max(vote, key=vote.get)
    valid_count = sum(1 for c in valid if c["decision"] == monster_name)

    if valid_count >= 3:
        confidence = "high"
    elif valid_count == 2:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "monster_name": monster_name,
        "confidence": confidence,
        "valid_count": valid_count,
        "uncertain_count": uncertain_count,
        "vote_detail": {k: round(v, 4) for k, v in vote.items()},
    }


# ----------------------------------------------------------------------------
# 单 crop 的判定：是否 confident
# ----------------------------------------------------------------------------
def decide_for_crop(
    topk: List[dict],
    accept_score_threshold: float = 0.70,
    margin_threshold: float = 0.05,
    min_score: float = 0.30,
    high_score_margin: float = 0.02,
) -> Tuple[str, float]:
    """
    返回 (decision, top1_score)
        decision == 类别名 表示接受
        decision == "uncertain" 表示不确定

    判定逻辑（满足任一即接受 Top-1）：
        路径 A（高分豁免）：
            top1_score >= accept_score_threshold
            且 top1_score - top2_score >= high_score_margin   ← margin 放松
            含义：分数已经很高，即使 Top-2 也跟得很紧，也认为 Top-1 可信
        路径 B（相对优势明显，适合小图库）：
            top1_score >= min_score
            且 top1_score - top2_score >= margin_threshold
            含义：分数没到 0.70，但要 Top-1 明显领先 Top-2 才能接受

    路径 A 用于"两强相争"的情况——比如 0.75 vs 0.70，分数都很高，
    DINOv2 对它们都"挺有把握"，但实际上往往就是 Top-1 那个类别。
    """
    if not topk:
        return "uncertain", 0.0
    top1 = topk[0]
    top1_score = float(top1["score"])
    top2_score = float(topk[1]["score"]) if len(topk) > 1 else 0.0
    margin = top1_score - top2_score

    # 路径 A：分数本身够高，margin 用宽松阈值
    if top1_score >= accept_score_threshold and margin >= high_score_margin:
        return top1["monster_name"], top1_score

    # 路径 B：分数过及格线，并且明显优于次类
    if top1_score >= min_score and margin >= margin_threshold:
        return top1["monster_name"], top1_score

    return "uncertain", top1_score
