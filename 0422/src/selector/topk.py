from __future__ import annotations

from typing import List

from .base import FrameSelector


class TopKSelector(FrameSelector):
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

        ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
        selected = ranked[:num_select]
        return sorted(selected, key=lambda i: timestamps[i])