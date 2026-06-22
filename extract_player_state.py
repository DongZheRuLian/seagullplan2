"""
批量提取 HP/MP 玩家状态。

用法：
    python extract_player_state.py \
        --image_dir data/dnf-PIC \
        --output_dir data/dnf-hp \
        --num_images 20
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from player_state_reader.read_player_state import read_player_state


def main():
    p = argparse.ArgumentParser("Batch extract player HP/MP state")
    p.add_argument("--image_dir", default="data/dnf-PIC")
    p.add_argument("--output_dir", default="data/dnf-hp")
    p.add_argument("--num_images", type=int, default=0, help="0=全部")
    p.add_argument("--config", default="data/player/player_config.json")
    args = p.parse_args()

    all_images = sorted([
        f for f in os.listdir(args.image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    if args.num_images > 0:
        all_images = all_images[:args.num_images]

    print(f"待处理: {len(all_images)} 张")
    os.makedirs(args.output_dir, exist_ok=True)

    results = []
    for i, filename in enumerate(all_images, start=1):
        image_path = os.path.join(args.image_dir, filename)
        print(f"[{i:03d}/{len(all_images)}] {filename} ... ", end="", flush=True)

        t0 = time.time()
        try:
            state = read_player_state(image_path, args.config)
        except Exception as e:
            print(f"失败: {e}")
            state = {"hp": {}, "mp": {}, "summary": "读取失败"}

        t1 = time.time()

        image_id = os.path.splitext(filename)[0]
        hp = state.get("hp", {})
        mp = state.get("mp", {})

        results.append({
            "image_id": image_id,
            "image": filename,
            "player_state": state,
        })

        hp_str = f"{hp.get('current','?')}/{hp.get('max','?')}" if hp.get("current") else f"{int((hp.get('ratio') or 0)*100)}%"
        mp_str = f"{mp.get('current','?')}/{mp.get('max','?')}" if mp.get("current") else f"{int((mp.get('ratio') or 0)*100)}%"
        print(f"HP={hp_str}({hp.get('state','?')}) MP={mp_str}({mp.get('state','?')}) [{t1-t0:.1f}s]")

    output_path = os.path.join(args.output_dir, "player_state_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[完成] {len(results)} 张，保存: {output_path}")


if __name__ == "__main__":
    main()
