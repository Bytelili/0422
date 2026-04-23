from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

import yaml
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data.videomme_dataset import VideoMMEDataset
from src.data.video_reader import (
    get_video_info,
    build_sample_timestamps,
    read_frame_at_timestamp,
)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_rgb_jpg(frame_rgb, save_path: Path, jpeg_quality: int = 95) -> None:
    img = Image.fromarray(frame_rgb)
    img.save(save_path, format="JPEG", quality=jpeg_quality)


def extract_one_video(
    video_id: str,
    video_path: Path,
    frames_root: Path,
    meta_root: Path,
    candidate_fps: float,
    jpeg_quality: int,
    overwrite: bool,
) -> Dict[str, Any]:
    video_frame_dir = frames_root / video_id
    video_meta_path = meta_root / f"{video_id}.json"

    if video_meta_path.exists() and not overwrite:
        with video_meta_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    ensure_dir(video_frame_dir)
    ensure_dir(meta_root)

    info = get_video_info(str(video_path))
    timestamps = build_sample_timestamps(info.duration_sec, candidate_fps)

    records = []
    for idx, ts in enumerate(timestamps):
        frame_path = video_frame_dir / f"{idx:06d}.jpg"

        if frame_path.exists() and not overwrite:
            actual_frame_idx = None
        else:
            frame_rgb, actual_frame_idx = read_frame_at_timestamp(str(video_path), ts)
            save_rgb_jpg(frame_rgb, frame_path, jpeg_quality=jpeg_quality)

        record = {
            "candidate_idx": idx,
            "timestamp_sec": ts,
            "frame_path": str(frame_path),
            "actual_frame_idx": actual_frame_idx,
        }
        records.append(record)

    meta = {
        "video_id": video_id,
        "video_path": str(video_path),
        "video_info": {
            "fps": info.fps,
            "num_frames": info.num_frames,
            "duration_sec": info.duration_sec,
            "width": info.width,
            "height": info.height,
        },
        "extract_config": {
            "candidate_fps": candidate_fps,
            "jpeg_quality": jpeg_quality,
            "overwrite": overwrite,
        },
        "num_candidates": len(records),
        "candidates": records,
    }

    with video_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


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
        help="Only process the first N samples for debugging",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    annotation_file = cfg["data"]["annotation_file"]
    video_dir = cfg["data"]["video_dir"]

    frames_root = Path(cfg["cache"]["candidate_frames_dir"])
    meta_root = Path(cfg["cache"]["candidate_meta_dir"])

    candidate_fps = float(cfg["extract"]["candidate_fps"])
    jpeg_quality = int(cfg["extract"]["jpeg_quality"])
    overwrite = bool(cfg["extract"]["overwrite"])

    dataset = VideoMMEDataset(annotation_file=annotation_file, video_dir=video_dir)

    # Video-MME 一段视频可能对应多道题，所以这里去重 video_id
    unique_videos = {}
    for sample in dataset.samples:
        if sample.video_id not in unique_videos:
            unique_videos[sample.video_id] = sample.video_path

    items = list(unique_videos.items())
    if args.limit is not None:
        items = items[: args.limit]

    print("=" * 80)
    print(f"[INFO] Unique videos to process: {len(items)}")
    print(f"[INFO] candidate_fps: {candidate_fps}")
    print(f"[INFO] frames_root   : {frames_root}")
    print(f"[INFO] meta_root     : {meta_root}")
    print("=" * 80)

    ensure_dir(frames_root)
    ensure_dir(meta_root)

    success = 0
    failed = 0
    failures = []

    for video_id, video_path in tqdm(items, desc="Extracting candidate frames"):
        try:
            meta = extract_one_video(
                video_id=video_id,
                video_path=video_path,
                frames_root=frames_root,
                meta_root=meta_root,
                candidate_fps=candidate_fps,
                jpeg_quality=jpeg_quality,
                overwrite=overwrite,
            )
            success += 1

        except Exception as e:
            failed += 1
            failures.append(
                {
                    "video_id": video_id,
                    "video_path": str(video_path),
                    "error": repr(e),
                }
            )

    print("\n" + "=" * 80)
    print(f"[DONE] success={success}, failed={failed}")
    if failures:
        print("[FAILED EXAMPLES]")
        for item in failures[:10]:
            print(item)

        fail_path = meta_root / "_failures.json"
        with fail_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        print(f"[INFO] failure log saved to: {fail_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()