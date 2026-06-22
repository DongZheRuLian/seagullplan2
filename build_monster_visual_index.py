"""
构建怪物视觉图库索引：
读取 gallery_dir 下每个子文件夹（子文件夹名 = 怪物类别），
对每张图片用 DINOv2 提取 L2-normalized embedding，
用 FAISS IndexFlatIP 建索引并保存。

用法：
    python build_monster_visual_index.py \
        --gallery_dir data/guawu \
        --model_name facebook/dinov2-small \
        --output_dir rag_index_dinov2 \
        --cpu-only
"""

import argparse
import os

# macOS 上 PyTorch 和 FAISS 都自带 OpenMP，会触发 "OMP: Error #15"，先放行
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import List

import numpy as np
from PIL import Image

from rag.visual_rag import (
    DinoV2Encoder,
    GalleryItem,
    build_faiss_index,
    save_faiss_index,
    save_metadata,
    select_device,
)


VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def collect_gallery(gallery_dir: str) -> List[GalleryItem]:
    items: List[GalleryItem] = []
    if not os.path.isdir(gallery_dir):
        raise FileNotFoundError(f"gallery_dir not found: {gallery_dir}")

    next_id = 0
    for monster_name in sorted(os.listdir(gallery_dir)):
        sub = os.path.join(gallery_dir, monster_name)
        if not os.path.isdir(sub):
            continue
        for fn in sorted(os.listdir(sub)):
            if not fn.lower().endswith(VALID_EXTS):
                continue
            items.append(
                GalleryItem(
                    id=next_id,
                    monster_name=monster_name,
                    image_path=os.path.join(sub, fn),
                )
            )
            next_id += 1
    return items


def main():
    parser = argparse.ArgumentParser("Build monster visual index with DINOv2")
    parser.add_argument("--gallery_dir", type=str, default="data/guawu",
                        help="怪物图库根目录，子文件夹名作为怪物类别")
    parser.add_argument("--model_name", type=str, default="facebook/dinov2-small")
    parser.add_argument("--output_dir", type=str, default="rag_index_dinov2")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    device = select_device(cpu_only=args.cpu_only)

    # 1. 收集图库
    items = collect_gallery(args.gallery_dir)
    if not items:
        raise RuntimeError(f"No images found in {args.gallery_dir}")
    print(f"[gallery] found {len(items)} images, "
          f"{len(set(it.monster_name for it in items))} categories")
    for it in items:
        print(f"  id={it.id:<3} {it.monster_name:<14} {it.image_path}")

    # 2. 加载 DINOv2
    encoder = DinoV2Encoder(model_name=args.model_name, device=device)

    # 3. 提取 embedding
    print(f"\n[encode] encoding {len(items)} images ...")
    images = [Image.open(it.image_path) for it in items]
    embeddings = encoder.encode_images(images)
    for img in images:
        img.close()
    print(f"[encode] embeddings shape = {embeddings.shape}")

    # 4. 构建 FAISS 索引
    index = build_faiss_index(embeddings)
    print(f"[faiss] built IndexFlatIP, ntotal = {index.ntotal}, dim = {index.d}")

    # 5. 保存
    os.makedirs(args.output_dir, exist_ok=True)
    index_path = os.path.join(args.output_dir, "monster_visual.index")
    metadata_path = os.path.join(args.output_dir, "monster_metadata.json")
    save_faiss_index(index, index_path)
    save_metadata(items, metadata_path)
    print(f"\n[done]")
    print(f"  index    -> {index_path}")
    print(f"  metadata -> {metadata_path}")


if __name__ == "__main__":
    main()
