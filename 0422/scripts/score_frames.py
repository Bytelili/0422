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

from src.data.videomme_dataset import VideoMMEDataset
from src.scorer.clip_scorer import CLIPFrameScorer


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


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
        help="Only process the first N QA samples for debugging",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    annotation_file = cfg["data"]["annotation_file"]
    video_dir = cfg["data"]["video_dir"]

    frame_meta_dir = Path(cfg["cache"]["candidate_meta_dir"])
    score_dir = Path(cfg["cache"]["score_dir"])
    ensure_dir(score_dir)

    scorer_type = cfg["scorer"]["type"]
    overwrite = bool(cfg["scorer"]["overwrite"])

    if scorer_type != "clip":
        raise NotImplementedError(f"Only clip scorer is implemented now, got: {scorer_type}")

    scorer = CLIPFrameScorer(
        model_name=cfg["scorer"]["clip_model_name"],
        device=cfg["scorer"]["device"],
        batch_size=int(cfg["scorer"]["batch_size"]),
    )

    dataset = VideoMMEDataset(annotation_file=annotation_file, video_dir=video_dir)
    samples = dataset.samples[: args.limit] if args.limit is not None else dataset.samples

    print("=" * 80)
    print(f"[INFO] Total QA samples to score: {len(samples)}")
    print(f"[INFO] scorer_type: {scorer_type}")
    print(f"[INFO] score_dir   : {score_dir}")
    print("=" * 80)

    success = 0
    failed = 0
    failures = []

    for sample in tqdm(samples, desc="Scoring candidate frames"):
        try:
            score_path = score_dir / f"{sample.sample_id}.json"
            if score_path.exists() and not overwrite:
                success += 1
                continue

            meta_path = frame_meta_dir / f"{sample.video_id}.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"Frame meta not found: {meta_path}")

            with meta_path.open("r", encoding="utf-8") as f:
                frame_meta = json.load(f)

            frame_paths = [item["frame_path"] for item in frame_meta["candidates"]]
            timestamps = [item["timestamp_sec"] for item in frame_meta["candidates"]]

            scores = scorer.score(sample.question, frame_paths)

            if len(scores) != len(frame_paths):
                raise RuntimeError(
                    f"Score count mismatch: len(scores)={len(scores)} vs len(frame_paths)={len(frame_paths)}"
                )

            records = []
            for i, (fp, ts, sc) in enumerate(zip(frame_paths, timestamps, scores)):
                records.append(
                    {
                        "candidate_idx": i,
                        "frame_path": fp,
                        "timestamp_sec": ts,
                        "score": float(sc),
                    }
                )

            out = {
                "sample_id": sample.sample_id,
                "video_id": sample.video_id,
                "question": sample.question,
                "options": sample.options,
                "answer": sample.answer,
                "scorer": {
                    "type": scorer_type,
                    "model_name": cfg["scorer"]["clip_model_name"],
                },
                "num_candidates": len(records),
                "scores": records,
            }

            with score_path.open("w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            success += 1

        except Exception as e:
            failed += 1
            failures.append(
                {
                    "sample_id": sample.sample_id,
                    "video_id": sample.video_id,
                    "error": repr(e),
                }
            )

    print("\n" + "=" * 80)
    print(f"[DONE] success={success}, failed={failed}")
    if failures:
        fail_path = score_dir / "_failures.json"
        with fail_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        print(f"[INFO] failure log saved to: {fail_path}")
        print("[FAILED EXAMPLES]")
        for item in failures[:10]:
            print(item)
    print("=" * 80)


if __name__ == "__main__":
    main()