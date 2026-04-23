from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]


@dataclass
class VideoMMESample:
    sample_id: str
    video_id: str
    video_path: Path
    question: str
    options: Dict[str, str]
    answer: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None


class VideoMMEDataset:
    def __init__(self, annotation_file: str, video_dir: str) -> None:
        self.annotation_file = Path(annotation_file)
        self.video_dir = Path(video_dir)

        if not self.annotation_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        if not self.video_dir.exists():
            raise FileNotFoundError(f"Video directory not found: {self.video_dir}")

        self.video_index = self._build_video_index(self.video_dir)
        self.samples = self._load_samples()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> VideoMMESample:
        return self.samples[idx]

    def _build_video_index(self, video_dir: Path) -> Dict[str, Path]:
        """
        建立一个 basename -> full path 的索引，方便根据 video_id 找视频。
        例如:
            xxx.mp4 -> {"xxx": "/.../xxx.mp4"}
        """
        index: Dict[str, Path] = {}
        for path in video_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                index[path.stem] = path
                # 同时也支持完整文件名索引
                index[path.name] = path
        return index

    def _load_json(self) -> Any:
        with self.annotation_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _unwrap_records(self, raw: Any) -> List[Dict[str, Any]]:
        """
        兼容几种常见 annotation json 结构：
        1) 顶层直接是 list[dict]
        2) {"data": [...]}
        3) {"questions": [...]}
        4) {"records": [...]}
        """
        if isinstance(raw, list):
            return raw

        if isinstance(raw, dict):
            for key in ["data", "questions", "records", "annotations", "items"]:
                if key in raw and isinstance(raw[key], list):
                    return raw[key]

        raise ValueError(
            "Unsupported annotation JSON structure. "
            "Please inspect the top-level keys or send me one sample."
        )

    def _pick_first_existing_key(self, record: Dict[str, Any], candidates: List[str]) -> Any:
        for key in candidates:
            if key in record and record[key] not in [None, ""]:
                return record[key]
        return None

    def _normalize_options(self, record: Dict[str, Any]) -> Dict[str, str]:
        """
        尽量兼容不同 options 结构：
        - {"A": "...", "B": "...", ...}
        - {"options": ["...", "...", "...", "..."]}
        - {"choices": [...]}
        - {"option_A": "...", "option_B": "...", ...}
        """
        # 情况1：字段里直接有 options / choices
        options = self._pick_first_existing_key(record, ["options", "choices"])
        if isinstance(options, dict):
            normalized = {}
            for k, v in options.items():
                kk = str(k).strip().upper().replace(".", "")
                if kk in {"A", "B", "C", "D"}:
                    normalized[kk] = str(v).strip()
            if normalized:
                return normalized

        if isinstance(options, list):
            letters = ["A", "B", "C", "D"]
            return {letters[i]: str(v).strip() for i, v in enumerate(options[:4])}

        # 情况2：分散字段
        option_a = self._pick_first_existing_key(record, ["A", "a", "option_A", "option_a"])
        option_b = self._pick_first_existing_key(record, ["B", "b", "option_B", "option_b"])
        option_c = self._pick_first_existing_key(record, ["C", "c", "option_C", "option_c"])
        option_d = self._pick_first_existing_key(record, ["D", "d", "option_D", "option_d"])

        if all(x is not None for x in [option_a, option_b, option_c, option_d]):
            return {
                "A": str(option_a).strip(),
                "B": str(option_b).strip(),
                "C": str(option_c).strip(),
                "D": str(option_d).strip(),
            }

        raise ValueError(f"Cannot parse options from record: {record}")

    def _normalize_answer(self, raw_answer: Any) -> Optional[str]:
        if raw_answer is None:
            return None
        ans = str(raw_answer).strip().upper().replace(".", "")
        if ans in {"A", "B", "C", "D"}:
            return ans
        return str(raw_answer).strip()

    def _resolve_video_path(self, video_field: str) -> Path:
        """
        根据 annotation 里的 video / video_id / video_name 找本地视频路径。
        """
        candidates = []

        raw = str(video_field).strip()
        if raw:
            candidates.append(raw)
            candidates.append(Path(raw).stem)

        for c in candidates:
            if c in self.video_index:
                return self.video_index[c]

        # 再试一轮：补齐扩展名
        for c in candidates:
            stem = Path(c).stem
            for ext in VIDEO_EXTENSIONS:
                trial_name = stem + ext
                if trial_name in self.video_index:
                    return self.video_index[trial_name]

        raise FileNotFoundError(
            f"Cannot resolve local video path for video field: {video_field}"
        )

    def _load_samples(self) -> List[VideoMMESample]:
        raw = self._load_json()
        records = self._unwrap_records(raw)

        samples: List[VideoMMESample] = []
        for idx, rec in enumerate(records):
            # 兼容不同字段命名
            sample_id = self._pick_first_existing_key(rec, ["sample_id", "id", "qid", "question_id"])
            if sample_id is None:
                sample_id = f"sample_{idx:06d}"

            video_field = self._pick_first_existing_key(
                rec,
                ["video", "video_id", "video_name", "vid", "video_path"]
            )
            if video_field is None:
                raise ValueError(f"Missing video field in record: {rec}")

            question = self._pick_first_existing_key(rec, ["question", "query", "prompt"])
            if question is None:
                raise ValueError(f"Missing question field in record: {rec}")

            options = self._normalize_options(rec)
            answer = self._normalize_answer(
                self._pick_first_existing_key(rec, ["answer", "gt_answer", "correct_answer", "label"])
            )

            video_path = self._resolve_video_path(str(video_field))

            meta = {
                k: v for k, v in rec.items()
                if k not in {
                    "sample_id", "id", "qid", "question_id",
                    "video", "video_id", "video_name", "vid", "video_path",
                    "question", "query", "prompt",
                    "options", "choices",
                    "A", "B", "C", "D", "a", "b", "c", "d",
                    "option_A", "option_B", "option_C", "option_D",
                    "option_a", "option_b", "option_c", "option_d",
                    "answer", "gt_answer", "correct_answer", "label"
                }
            }

            samples.append(
                VideoMMESample(
                    sample_id=str(sample_id),
                    video_id=Path(str(video_field)).stem,
                    video_path=video_path,
                    question=str(question).strip(),
                    options=options,
                    answer=answer,
                    meta=meta,
                )
            )

        return samples