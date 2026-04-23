from __future__ import annotations

from typing import List

from .base import FrameSelector


class UniformSelector(FrameSelector):
    def select(
        self,
        scores: List[float],
        timestamps: List[float],
        num_select: int,
    ) -> List[int]:
        n = len(scores)
        if n == 0:
            return []
        if num_select >= n:
            return list(range(n))
        if num_select <= 0:
            return []

        # 均匀取 index
        if num_select == 1:
            return [n // 2]

        selected = []
        for i in range(num_select):
            idx = round(i * (n - 1) / (num_select - 1))
            selected.append(int(idx))

        # 去重并按时间顺序返回
        selected = sorted(set(selected))
        return selected