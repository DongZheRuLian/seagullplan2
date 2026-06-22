"""
Build a DINOv2 + FAISS visual RAG index for Honor of Kings heroes.

Expected gallery layout:

    data/honor/hero_gallery/
      干将莫邪/
        001.png
        002.png
      孙尚香/
        001.png
        ...

Each subdirectory name is used as the hero name. The resulting metadata uses
`hero_name`, but the state reader also accepts older `monster_name` metadata.

Usage:
    python3 build_honor_hero_visual_index.py \
      --gallery_dir data/honor/hero_gallery \
      --output_dir rag_index_honor_heroes \
      --cpu-only
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from PIL import Image

from rag.visual_rag import (
    DinoV2Encoder,
    build_faiss_index,
    save_faiss_index,
    select_device,
)


VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_hero_gallery(gallery_dir: Path) -> List[Dict[str, object]]:
    if not gallery_dir.is_dir():
        raise FileNotFoundError(f"gallery_dir not found: {gallery_dir}")

    items: List[Dict[str, object]] = []
    next_id = 0
    for hero_dir in sorted(p for p in gallery_dir.iterdir() if p.is_dir()):
        hero_name = hero_dir.name
        for image_path in sorted(hero_dir.iterdir()):
            if image_path.suffix.lower() not in VALID_EXTS:
                continue
            items.append(
                {
                    "id": next_id,
                    "hero_name": hero_name,
                    "image_path": str(image_path),
                    "sample_path": str(image_path),
                }
            )
            next_id += 1
    return items


def save_hero_metadata(items: List[Dict[str, object]], metadata_path: Path) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps({"items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build Honor hero visual index with DINOv2")
    p.add_argument("--gallery_dir", type=Path, default=Path("data/honor/hero_gallery"))
    p.add_argument("--model_name", type=str, default="facebook/dinov2-small")
    p.add_argument("--output_dir", type=Path, default=Path("rag_index_honor_heroes"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--cpu-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    items = collect_hero_gallery(args.gallery_dir)
    if not items:
        raise RuntimeError(f"No hero images found in {args.gallery_dir}")

    hero_count = len({str(it["hero_name"]) for it in items})
    print(f"[gallery] found {len(items)} images from {hero_count} heroes")

    device = select_device(cpu_only=args.cpu_only)
    encoder = DinoV2Encoder(model_name=args.model_name, device=device)

    all_embeddings = []
    for start in range(0, len(items), args.batch_size):
        batch = items[start:start + args.batch_size]
        images = [Image.open(str(it["image_path"])) for it in batch]
        all_embeddings.append(encoder.encode_images(images))
        for img in images:
            img.close()
        print(f"[encode] {min(start + args.batch_size, len(items))}/{len(items)}")

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    index = build_faiss_index(embeddings)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "hero_visual.index"
    metadata_path = args.output_dir / "hero_metadata.json"
    save_faiss_index(index, str(index_path))
    save_hero_metadata(items, metadata_path)

    print("[done]")
    print(f"  index    -> {index_path}")
    print(f"  metadata -> {metadata_path}")


if __name__ == "__main__":
    main()
