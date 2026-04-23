from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class FrameSelector(ABC):
    @abstractmethod
    def select(
        self,
        scores: List[float],
        timestamps: List[float],
        num_select: int,
    ) -> List[int]:
        """
        输入:
            scores: 每个候选帧的分数
            timestamps: 每个候选帧的时间戳
            num_select: 最终要选多少帧
        输出:
            被选中的 candidate index 列表
        """
        raise NotImplementedError