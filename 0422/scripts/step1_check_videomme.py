from __future__ import annotations

import argparse
import sys
from pathlib import Path
import yaml

# 让脚本能找到 src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data.videomme_dataset import VideoMMEDataset
from src.data.prompt_builder import build_mc_prompt


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "paths.yaml"),
        help="Path to yaml config file",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    annotation_file = cfg["data"]["annotation_file"]
    video_dir = cfg["data"]["video_dir"]
    num_debug_samples = int(cfg["runtime"].get("debug_num_samples", 5))

    dataset = VideoMMEDataset(
        annotation_file=annotation_file,
        video_dir=video_dir,
    )

    print("=" * 80)
    print(f"[INFO] Loaded dataset successfully.")
    print(f"[INFO] Number of samples: {len(dataset)}")
    print("=" * 80)

    num_show = min(num_debug_samples, len(dataset))
    for i in range(num_show):
        sample = dataset[i]
        prompt = build_mc_prompt(sample.question, sample.options)

        print(f"\n[Sample {i}]")
        print(f"sample_id : {sample.sample_id}")
        print(f"video_id  : {sample.video_id}")
        print(f"video_path: {sample.video_path}")
        print(f"question  : {sample.question}")
        print(f"options   : {sample.options}")
        print(f"answer    : {sample.answer}")
        print("-" * 40)
        print("Prompt preview:")
        print(prompt)
        print("-" * 40)

    print("\n[OK] Step-1 passed: annotation parsing + video path resolving + prompt building.")


if __name__ == "__main__":
    main()