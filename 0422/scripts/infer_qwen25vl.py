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

from src.data.prompt_builder import build_mc_prompt
from src.model.qwen25vl_runner import Qwen25VLRunner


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
        help="Only process the first N selected files for debugging",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    selected_dir = Path(cfg["cache"]["selected_dir"])
    pred_dir = Path(cfg["output"]["pred_dir"])
    ensure_dir(pred_dir)

    overwrite = bool(cfg["inference"]["overwrite"])

    runner = Qwen25VLRunner(
        model_path=cfg["model"]["qwen25vl_model_path"],
        device=cfg["inference"]["device"],
        torch_dtype=cfg["inference"]["torch_dtype"],
        device_map=cfg["inference"]["device_map"],
        attn_implementation=cfg["inference"]["attn_implementation"],
        min_pixels=cfg["inference"]["min_pixels"],
        max_pixels=cfg["inference"]["max_pixels"],
        max_new_tokens=int(cfg["inference"]["max_new_tokens"]),
        do_sample=bool(cfg["inference"]["do_sample"]),
        temperature=float(cfg["inference"]["temperature"]),
        top_p=float(cfg["inference"]["top_p"]),
    )

    selected_files = sorted(selected_dir.glob("*.json"))
    selected_files = [p for p in selected_files if not p.name.startswith("_")]

    if args.limit is not None:
        selected_files = selected_files[: args.limit]

    print("=" * 80)
    print(f"[INFO] selected_files : {len(selected_files)}")
    print(f"[INFO] pred_dir       : {pred_dir}")
    print("=" * 80)

    success = 0
    failed = 0
    failures = []

    for selected_path in tqdm(selected_files, desc="Running Qwen2.5-VL inference"):
        try:
            with selected_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            out_path = pred_dir / f"{data['sample_id']}.json"
            if out_path.exists() and not overwrite:
                success += 1
                continue

            question = data["question"]
            options = data["options"]
            answer = data.get("answer", None)

            selected_items = data["selected"]
            frame_paths = [item["frame_path"] for item in selected_items]

            prompt = build_mc_prompt(question=question, options=options)

            pred = runner.predict_option(
                frame_paths=frame_paths,
                prompt=prompt,
            )

            out = {
                "sample_id": data["sample_id"],
                "video_id": data["video_id"],
                "question": question,
                "options": options,
                "answer": answer,
                "selector": data["selector"],
                "num_selected": data["num_selected"],
                "selected_frame_paths": frame_paths,
                "prompt": prompt,
                "prediction": {
                    "raw_text": pred["raw_text"],
                    "pred_letter": pred["pred_letter"],
                },
            }

            with out_path.open("w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            success += 1

        except Exception as e:
            failed += 1
            failures.append(
                {
                    "selected_file": str(selected_path),
                    "error": repr(e),
                }
            )

    print("\n" + "=" * 80)
    print(f"[DONE] success={success}, failed={failed}")
    if failures:
        fail_path = pred_dir / "_failures.json"
        with fail_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        print(f"[INFO] failure log saved to: {fail_path}")
        print("[FAILED EXAMPLES]")
        for item in failures[:10]:
            print(item)
    print("=" * 80)


if __name__ == "__main__":
    main()