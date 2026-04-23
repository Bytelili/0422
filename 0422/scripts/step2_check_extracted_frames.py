from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=str, required=True, help="Path to one frame meta json")
    args = parser.parse_args()

    meta_path = Path(args.meta)
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta file not found: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    print("=" * 80)
    print(f"video_id       : {meta['video_id']}")
    print(f"video_path     : {meta['video_path']}")
    print(f"duration_sec   : {meta['video_info']['duration_sec']}")
    print(f"video_fps      : {meta['video_info']['fps']}")
    print(f"num_frames     : {meta['video_info']['num_frames']}")
    print(f"num_candidates : {meta['num_candidates']}")
    print(f"candidate_fps  : {meta['extract_config']['candidate_fps']}")
    print("=" * 80)

    candidates = meta["candidates"]
    preview = candidates[:3] + candidates[-3:] if len(candidates) > 6 else candidates

    for item in preview:
        print(
            f"idx={item['candidate_idx']:06d} | "
            f"ts={item['timestamp_sec']:.3f}s | "
            f"actual_frame_idx={item['actual_frame_idx']} | "
            f"path={item['frame_path']}"
        )

    print("=" * 80)
    print("[OK] Candidate frame metadata looks readable.")


if __name__ == "__main__":
    main()