from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", type=str, required=True, help="Path to one selected json")
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    selected_path = Path(args.selected)
    if not selected_path.exists():
        raise FileNotFoundError(f"Selected file not found: {selected_path}")

    with selected_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print(f"sample_id      : {data['sample_id']}")
    print(f"video_id       : {data['video_id']}")
    print(f"question       : {data['question']}")
    print(f"options        : {data['options']}")
    print(f"answer         : {data['answer']}")
    print(f"selector       : {data['selector']['type']}")
    print(f"num_candidates : {data['num_candidates']}")
    print(f"num_selected   : {data['num_selected']}")
    print("=" * 80)

    items = data["selected"]
    show_n = min(args.topk, len(items))

    for item in items[:show_n]:
        print(
            f"idx={item['candidate_idx']:06d} | "
            f"ts={item['timestamp_sec']:.3f}s | "
            f"score={item['score']:.6f} | "
            f"path={item['frame_path']}"
        )

    print("=" * 80)
    print("[OK] Selected result looks readable.")


if __name__ == "__main__":
    main()