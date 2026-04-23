from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/paths.yaml",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    pred_dir = Path(cfg["output"]["pred_dir"])
    merged_result_file = Path(cfg["output"]["merged_result_file"])
    merged_result_file.parent.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob("*.json"))
    pred_files = [p for p in pred_files if not p.name.startswith("_")]

    merged: List[Dict[str, Any]] = []

    for pred_path in pred_files:
        with pred_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        merged.append(
            {
                "sample_id": data["sample_id"],
                "video_id": data["video_id"],
                "question": data["question"],
                "pred_letter": data["prediction"]["pred_letter"],
                "raw_text": data["prediction"]["raw_text"],
                "gt_answer": data.get("answer", None),
            }
        )

    with merged_result_file.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"[DONE] merged {len(merged)} predictions")
    print(f"[INFO] saved to: {merged_result_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()