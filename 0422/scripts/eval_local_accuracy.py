from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.eval.local_eval import (
    load_prediction_records,
    compute_basic_metrics,
    collect_wrong_examples,
    metrics_to_pretty_lines,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=str, required=True, help="Prediction directory")
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to save metrics json",
    )
    parser.add_argument(
        "--max-wrong",
        type=int,
        default=20,
        help="How many wrong examples to save",
    )
    args = parser.parse_args()

    records = load_prediction_records(args.pred_dir)
    metrics = compute_basic_metrics(records)
    wrong_examples = collect_wrong_examples(records, max_examples=args.max_wrong)

    print("=" * 80)
    print(f"[Local Accuracy Evaluation] pred_dir = {args.pred_dir}")
    print("=" * 80)
    for line in metrics_to_pretty_lines(metrics):
        print(line)
    print("=" * 80)

    if wrong_examples:
        print("[Wrong example preview]")
        for item in wrong_examples[:5]:
            print(
                f"sample_id={item['sample_id']} | "
                f"gt={item['gt_answer']} | pred={item['pred_letter']} | "
                f"question={item['question'][:100]}"
            )
        print("=" * 80)

    if args.save_json is not None:
        save_path = Path(args.save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "pred_dir": args.pred_dir,
            "metrics": metrics,
            "wrong_examples": wrong_examples,
        }
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Metrics saved to: {save_path}")


if __name__ == "__main__":
    main()