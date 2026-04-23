from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: Path
    fps: float
    num_frames: int
    duration_sec: float
    width: int
    height: int


def get_video_info(video_path: str) -> VideoInfo:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if fps <= 0:
        fps = 25.0  # 保底值，避免异常视频元信息出错

    duration_sec = num_frames / fps if num_frames > 0 else 0.0

    return VideoInfo(
        path=path,
        fps=fps,
        num_frames=num_frames,
        duration_sec=duration_sec,
        width=width,
        height=height,
    )


def build_sample_timestamps(duration_sec: float, candidate_fps: float) -> List[float]:
    """
    按固定 fps 生成候选时间戳。
    例如 1fps 时：
    [0.0, 1.0, 2.0, ...]
    """
    if candidate_fps <= 0:
        raise ValueError(f"candidate_fps must be > 0, got {candidate_fps}")

    if duration_sec <= 0:
        return [0.0]

    interval = 1.0 / candidate_fps
    n = max(1, int(math.floor(duration_sec / interval)) + 1)
    timestamps = [round(i * interval, 6) for i in range(n)]

    # 避免最后一个时间戳超过视频长度太多
    timestamps = [min(t, max(0.0, duration_sec - 1e-6)) for t in timestamps]
    return timestamps


def read_frame_at_timestamp(video_path: str, timestamp_sec: float) -> Tuple[np.ndarray, int]:
    """
    读取某个时间点对应的一帧。
    返回:
      frame_rgb: RGB 格式图像
      actual_frame_idx: 实际读取到的帧号
    """
    info = get_video_info(video_path)
    target_frame_idx = int(round(timestamp_sec * info.fps))
    target_frame_idx = max(0, min(target_frame_idx, max(0, info.num_frames - 1)))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
    ok, frame_bgr = cap.read()

    if not ok or frame_bgr is None:
        # 如果 seek 失败，退化到按时间 seek
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
        ok, frame_bgr = cap.read()

    actual_frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    cap.release()

    if not ok or frame_bgr is None:
        raise RuntimeError(
            f"Failed to read frame at timestamp={timestamp_sec:.3f}s from {video_path}"
        )

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb, max(0, actual_frame_idx)