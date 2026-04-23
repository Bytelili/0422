from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.selector.uniform import UniformSelector
from src.selector.topk import TopKSelector
from src.selector.bin_selector import BinSelector
from src.selector.adaptive_aks import AdaptiveAKSSelector


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_selector(cfg: Dict[str, Any]):
    selector_type = cfg["selector"]["type"]

    if selector_type == "uniform":
        return UniformSelector()
    if selector_type == "topk":
        return TopKSelector()
    if selector_type == "bin":
        return BinSelector(max_depth=int(cfg["selector"]["bin_max_depth"]))
    if selector_type == "adaptive_aks":
        return AdaptiveAKSSelector(
            max_depth=int(cfg["selector"]["aks_max_depth"]),
            score_threshold=float(cfg["selector"]["aks_score_threshold"]),
        )

    raise ValueError(f"Unsupported selector type: {selector_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "paths.yaml"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N score files for debugging",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    score_dir = Path(cfg["cache"]["score_dir"])
    selected_dir = Path(cfg["cache"]["selected_dir"])
    ensure_dir(selected_dir)

    selector = build_selector(cfg)
    selector_type = cfg["selector"]["type"]
    num_select = int(cfg["selector"]["num_select"])
    overwrite = bool(cfg["selector"]["overwrite"])

    score_files = sorted(score_dir.glob("*.json"))
    score_files = [p for p in score_files if not p.name.startswith("_")]

    if args.limit is not None:
        score_files = score_files[: args.limit]

    print("=" * 80)
    print(f"[INFO] selector_type : {selector_type}")
    print(f"[INFO] num_select    : {num_select}")
    print(f"[INFO] score_files    : {len(score_files)}")
    print(f"[INFO] selected_dir   : {selected_dir}")
    print("=" * 80)

    success = 0
    failed = 0
    failures = []

    for score_path in tqdm(score_files, desc="Selecting frames"):
        try:
            with score_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            out_path = selected_dir / f"{data['sample_id']}.json"
            if out_path.exists() and not overwrite:
                success += 1
                continue

            score_items = data["scores"]
            scores = [float(item["score"]) for item in score_items]
            timestamps = [float(item["timestamp_sec"]) for item in score_items]

            chosen_indices = selector.select(
                scores=scores,
                timestamps=timestamps,
                num_select=num_select,
            )

            selected_records = []
            chosen_set = set(chosen_indices)
            for item in score_items:
                if item["candidate_idx"] in chosen_set:
                    selected_records.append(item)

            selected_records = sorted(
                selected_records,
                key=lambda x: x["timestamp_sec"]
            )

            out = {
                "sample_id": data["sample_id"],
                "video_id": data["video_id"],
                "question": data["question"],
                "options": data["options"],
                "answer": data["answer"],
                "selector": {
                    "type": selector_type,
                    "num_select": num_select,
                    "config": cfg["selector"],
                },
                "num_candidates": len(score_items),
                "num_selected": len(selected_records),
                "selected": selected_records,
            }

            with out_path.open("w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            success += 1

        except Exception as e:
            failed += 1
            failures.append(
                {
                    "score_file": str(score_path),
                    "error": repr(e),
                }
            )

    print("\n" + "=" * 80)
    print(f"[DONE] success={success}, failed={failed}")
    if failures:
        fail_path = selected_dir / "_failures.json"
        with fail_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        print(f"[INFO] failure log saved to: {fail_path}")
        print("[FAILED EXAMPLES]")
        for item in failures[:10]:
            print(item)
    print("=" * 80)


if __name__ == "__main__":
    main()