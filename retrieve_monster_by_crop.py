"""
对单个 crop 图片做 DINOv2 + FAISS 检索（调试 / 单元测试用）。

用法：
    python retrieve_monster_by_crop.py \
        --crop_path outputs/crops/crop_001.png \
        --model_name facebook/dinov2-small \
        --index_path rag_index_dinov2/monster_visual.index \
        --metadata_path rag_index_dinov2/monster_metadata.json \
        --top_k 3 \
        --cpu-only
"""

import argparse
import os

# macOS 上 PyTorch 和 FAISS 都自带 OpenMP，会触发 "OMP: Error #15"，先放行
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from rag.visual_rag import (
    DinoV2Encoder,
    load_faiss_index,
    load_metadata,
    search_topk_by_class,
    select_device,
)


def main():
    parser = argparse.ArgumentParser("Retrieve monster by crop")
    parser.add_argument("--crop_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="facebook/dinov2-small")
    parser.add_argument("--index_path", type=str,
                        default="rag_index_dinov2/monster_visual.index")
    parser.add_argument("--metadata_path", type=str,
                        default="rag_index_dinov2/monster_metadata.json")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    device = select_device(cpu_only=args.cpu_only)

    encoder = DinoV2Encoder(model_name=args.model_name, device=device)
    index = load_faiss_index(args.index_path)
    metadata = load_metadata(args.metadata_path)

    emb = encoder.encode_image_path(args.crop_path)
    topk = search_topk_by_class(index, metadata, emb, top_k=args.top_k)

    print(f"\nQuery: {args.crop_path}")
    if not topk:
        print("(no result)")
        return
    for i, r in enumerate(topk, start=1):
        print(f"Top-{i}: {r['monster_name']}, score={r['score']:.4f}, "
              f"sample={r['sample_path']}")


if __name__ == "__main__":
    main()
