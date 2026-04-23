from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.eval.local_eval import (
    load_prediction_records,
    compute_basic_metrics,
    compute_pairwise_against_reference,
)


def parse_run_arg(run_arg: str) -> Tuple[str, str]:
    if "=" not in run_arg:
        raise ValueError(
            f"Invalid --run format: {run_arg}. "
            f"Expected name=path, e.g. uniform=outputs/preds_uniform"
        )
    name, path = run_arg.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Invalid --run value: {run_arg}")
    return name, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec in the format name=pred_dir. Can be repeated.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to save comparison json",
    )
    parser.add_argument(
        "--save-csv",
        type=str,
        default=None,
        help="Optional path to save summary csv",
    )
    args = parser.parse_args()

    runs: List[Tuple[str, str]] = [parse_run_arg(x) for x in args.run]
    if len(runs) < 2:
        raise ValueError("At least two --run entries are required for comparison")

    run_records: Dict[str, list] = {}
    run_metrics: Dict[str, dict] = {}

    print("=" * 80)
    print("[Loading prediction runs]")
    print("=" * 80)

    for name, pred_dir in runs:
        records = load_prediction_records(pred_dir)
        metrics = compute_basic_metrics(records)
        run_records[name] = records
        run_metrics[name] = metrics

        print(
            f"{name:>16s} | total={metrics['total_samples']:5d} | "
            f"correct={metrics['num_correct']:5d} | "
            f"strict_acc={metrics['strict_accuracy']:.4f} | "
            f"valid_acc={metrics['valid_accuracy']:.4f}"
        )

    print("=" * 80)

    ref_name = runs[0][0]
    ref_records = run_records[ref_name]

    pairwise = {}
    for name, _ in runs[1:]:
        pairwise[name] = compute_pairwise_against_reference(
            ref_records=ref_records,
            other_records=run_records[name],
        )

    # 打印摘要
    print(f"[Reference run] {ref_name}")
    print("=" * 80)
    for name, comp in pairwise.items():
        delta = comp["other_accuracy_on_common"] - comp["ref_accuracy_on_common"]
        print(
            f"{name:>16s} | common={comp['num_common_samples']:5d} | "
            f"ref_acc={comp['ref_accuracy_on_common']:.4f} | "
            f"other_acc={comp['other_accuracy_on_common']:.4f} | "
            f"delta={delta:+.4f} | "
            f"other_only_correct={comp['other_only_correct']:4d} | "
            f"ref_only_correct={comp['ref_only_correct']:4d}"
        )
    print("=" * 80)

    if args.save_json is not None:
        save_path = Path(args.save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "reference_run": ref_name,
            "run_metrics": run_metrics,
            "pairwise_against_reference": pairwise,
        }
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Comparison JSON saved to: {save_path}")

    if args.save_csv is not None:
        save_csv = Path(args.save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with save_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "run_name",
                    "total_samples",
                    "num_correct",
                    "strict_accuracy",
                    "valid_accuracy",
                    "num_invalid_pred",
                ]
            )
            for name, _ in runs:
                m = run_metrics[name]
                writer.writerow(
                    [
                        name,
                        m["total_samples"],
                        m["num_correct"],
                        f"{m['strict_accuracy']:.6f}",
                        f"{m['valid_accuracy']:.6f}",
                        m["num_invalid_pred"],
                    ]
                )
        print(f"[INFO] Summary CSV saved to: {save_csv}")


if __name__ == "__main__":
    main()