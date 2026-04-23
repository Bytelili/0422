from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=str, required=True, help="Path to one prediction json")
    args = parser.parse_args()

    pred_path = Path(args.pred)
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")

    with pred_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print(f"sample_id   : {data['sample_id']}")
    print(f"video_id    : {data['video_id']}")
    print(f"question    : {data['question']}")
    print(f"options     : {data['options']}")
    print(f"gt_answer   : {data.get('answer', None)}")
    print(f"pred_letter : {data['prediction']['pred_letter']}")
    print("-" * 80)
    print("raw_text:")
    print(data["prediction"]["raw_text"])
    print("-" * 80)
    print("selected_frame_paths (first 10):")
    for p in data["selected_frame_paths"][:10]:
        print(p)
    print("=" * 80)
    print("[OK] Prediction file looks readable.")


if __name__ == "__main__":
    main()