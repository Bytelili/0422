from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", type=str, required=True, help="Path to one score json")
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    score_path = Path(args.score)
    if not score_path.exists():
        raise FileNotFoundError(f"Score file not found: {score_path}")

    with score_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print(f"sample_id      : {data['sample_id']}")
    print(f"video_id       : {data['video_id']}")
    print(f"question       : {data['question']}")
    print(f"options        : {data['options']}")
    print(f"answer         : {data['answer']}")
    print(f"scorer         : {data['scorer']}")
    print(f"num_candidates : {data['num_candidates']}")
    print("=" * 80)

    items = data["scores"]
    items_sorted = sorted(items, key=lambda x: x["score"], reverse=True)

    topk = min(args.topk, len(items_sorted))
    print(f"[Top-{topk} candidates]")
    for item in items_sorted[:topk]:
        print(
            f"idx={item['candidate_idx']:06d} | "
            f"ts={item['timestamp_sec']:.3f}s | "
            f"score={item['score']:.6f} | "
            f"path={item['frame_path']}"
        )

    print("=" * 80)
    print("[OK] Score file looks readable.")


if __name__ == "__main__":
    main()