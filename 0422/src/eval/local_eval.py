from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


VALID_OPTIONS = {"A", "B", "C", "D"}


@dataclass
class PredictionRecord:
    sample_id: str
    video_id: str
    question: str
    gt_answer: Optional[str]
    pred_letter: Optional[str]
    raw_text: str
    selector_type: Optional[str]
    pred_path: str

    @property
    def is_valid_pred(self) -> bool:
        return self.pred_letter in VALID_OPTIONS

    @property
    def has_gt(self) -> bool:
        return self.gt_answer in VALID_OPTIONS

    @property
    def is_correct(self) -> bool:
        return self.has_gt and self.is_valid_pred and self.gt_answer == self.pred_letter


def _normalize_option(x: Optional[str]) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip().upper().replace(".", "")
    if s in VALID_OPTIONS:
        return s
    return None


def load_prediction_records(pred_dir: str) -> List[PredictionRecord]:
    pred_root = Path(pred_dir)
    if not pred_root.exists():
        raise FileNotFoundError(f"Prediction directory not found: {pred_root}")

    records: List[PredictionRecord] = []
    pred_files = sorted(pred_root.glob("*.json"))
    pred_files = [p for p in pred_files if not p.name.startswith("_")]

    for pred_path in pred_files:
        with pred_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        selector_type = None
        if isinstance(data.get("selector"), dict):
            selector_type = data["selector"].get("type", None)

        record = PredictionRecord(
            sample_id=str(data.get("sample_id")),
            video_id=str(data.get("video_id")),
            question=str(data.get("question", "")),
            gt_answer=_normalize_option(data.get("answer", None)),
            pred_letter=_normalize_option(
                data.get("prediction", {}).get("pred_letter", None)
            ),
            raw_text=str(data.get("prediction", {}).get("raw_text", "")),
            selector_type=selector_type,
            pred_path=str(pred_path),
        )
        records.append(record)

    return records


def compute_basic_metrics(records: List[PredictionRecord]) -> Dict:
    total = len(records)
    has_gt = sum(r.has_gt for r in records)
    valid_pred = sum(r.is_valid_pred for r in records)
    invalid_pred = total - valid_pred
    correct = sum(r.is_correct for r in records)

    strict_accuracy = correct / total if total > 0 else 0.0
    valid_accuracy = correct / valid_pred if valid_pred > 0 else 0.0
    labeled_accuracy = correct / has_gt if has_gt > 0 else 0.0

    selector_types = sorted(set(r.selector_type for r in records if r.selector_type is not None))

    return {
        "total_samples": total,
        "num_with_gt": has_gt,
        "num_valid_pred": valid_pred,
        "num_invalid_pred": invalid_pred,
        "num_correct": correct,
        "strict_accuracy": strict_accuracy,
        "valid_accuracy": valid_accuracy,
        "labeled_accuracy": labeled_accuracy,
        "selector_types_found": selector_types,
    }


def collect_wrong_examples(
    records: List[PredictionRecord],
    max_examples: int = 20,
) -> List[Dict]:
    wrong = [r for r in records if r.has_gt and not r.is_correct]
    wrong = wrong[:max_examples]
    return [
        {
            "sample_id": r.sample_id,
            "video_id": r.video_id,
            "gt_answer": r.gt_answer,
            "pred_letter": r.pred_letter,
            "question": r.question,
            "raw_text": r.raw_text,
            "selector_type": r.selector_type,
            "pred_path": r.pred_path,
        }
        for r in wrong
    ]


def build_record_index(records: List[PredictionRecord]) -> Dict[str, PredictionRecord]:
    return {r.sample_id: r for r in records}


def compute_pairwise_against_reference(
    ref_records: List[PredictionRecord],
    other_records: List[PredictionRecord],
) -> Dict:
    ref_map = build_record_index(ref_records)
    oth_map = build_record_index(other_records)

    common_ids = sorted(set(ref_map.keys()) & set(oth_map.keys()))
    ref_only_ids = sorted(set(ref_map.keys()) - set(oth_map.keys()))
    oth_only_ids = sorted(set(oth_map.keys()) - set(ref_map.keys()))

    both_correct = 0
    ref_only_correct = 0
    oth_only_correct = 0
    both_wrong = 0

    improvement_cases = []
    regression_cases = []

    for sid in common_ids:
        r = ref_map[sid]
        o = oth_map[sid]

        r_ok = r.is_correct
        o_ok = o.is_correct

        if r_ok and o_ok:
            both_correct += 1
        elif r_ok and not o_ok:
            ref_only_correct += 1
            regression_cases.append(
                {
                    "sample_id": sid,
                    "video_id": o.video_id,
                    "question": o.question,
                    "gt_answer": o.gt_answer,
                    "ref_pred": r.pred_letter,
                    "other_pred": o.pred_letter,
                }
            )
        elif (not r_ok) and o_ok:
            oth_only_correct += 1
            improvement_cases.append(
                {
                    "sample_id": sid,
                    "video_id": o.video_id,
                    "question": o.question,
                    "gt_answer": o.gt_answer,
                    "ref_pred": r.pred_letter,
                    "other_pred": o.pred_letter,
                }
            )
        else:
            both_wrong += 1

    ref_acc_common = (
        (both_correct + ref_only_correct) / len(common_ids) if len(common_ids) > 0 else 0.0
    )
    oth_acc_common = (
        (both_correct + oth_only_correct) / len(common_ids) if len(common_ids) > 0 else 0.0
    )

    return {
        "num_common_samples": len(common_ids),
        "num_ref_only_samples": len(ref_only_ids),
        "num_other_only_samples": len(oth_only_ids),
        "ref_accuracy_on_common": ref_acc_common,
        "other_accuracy_on_common": oth_acc_common,
        "both_correct": both_correct,
        "ref_only_correct": ref_only_correct,
        "other_only_correct": oth_only_correct,
        "both_wrong": both_wrong,
        "improvement_cases_preview": improvement_cases[:20],
        "regression_cases_preview": regression_cases[:20],
    }


def metrics_to_pretty_lines(metrics: Dict) -> List[str]:
    return [
        f"total_samples     : {metrics['total_samples']}",
        f"num_with_gt       : {metrics['num_with_gt']}",
        f"num_valid_pred    : {metrics['num_valid_pred']}",
        f"num_invalid_pred  : {metrics['num_invalid_pred']}",
        f"num_correct       : {metrics['num_correct']}",
        f"strict_accuracy   : {metrics['strict_accuracy']:.4f}",
        f"valid_accuracy    : {metrics['valid_accuracy']:.4f}",
        f"labeled_accuracy  : {metrics['labeled_accuracy']:.4f}",
        f"selector_types    : {metrics['selector_types_found']}",
    ]