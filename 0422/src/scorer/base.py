from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class FrameScorer(ABC):
    @abstractmethod
    def score(self, question: str, frame_paths: List[str]) -> List[float]:
        """
        给定一个问题和若干候选帧路径，返回每帧分数。
        """
        raise NotImplementedError