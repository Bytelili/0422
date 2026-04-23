from __future__ import annotations

from typing import List

from .base import FrameSelector


class BinSelector(FrameSelector):
    def __init__(self, max_depth: int = 6) -> None:
        self.max_depth = max_depth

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

        indices = sorted(range(n), key=lambda i: timestamps[i])
        selected = self._recursive_select(
            indices=indices,
            scores=scores,
            timestamps=timestamps,
            budget=num_select,
            depth=0,
        )

        # 去重并按时间返回
        selected = sorted(set(selected), key=lambda i: timestamps[i])

        # 若递归后数量不足，补 topk
        if len(selected) < num_select:
            remaining = [i for i in range(n) if i not in set(selected)]
            remaining = sorted(remaining, key=lambda i: scores[i], reverse=True)
            selected.extend(remaining[: num_select - len(selected)])
            selected = sorted(set(selected), key=lambda i: timestamps[i])

        return selected[:num_select]

    def _recursive_select(
        self,
        indices: List[int],
        scores: List[float],
        timestamps: List[float],
        budget: int,
        depth: int,
    ) -> List[int]:
        if budget <= 0 or len(indices) == 0:
            return []

        if budget >= len(indices):
            return indices

        if budget == 1 or depth >= self.max_depth or len(indices) == 1:
            best = max(indices, key=lambda i: scores[i])
            return [best]

        t_min = timestamps[indices[0]]
        t_max = timestamps[indices[-1]]

        if t_max <= t_min:
            ranked = sorted(indices, key=lambda i: scores[i], reverse=True)
            return ranked[:budget]

        mid = 0.5 * (t_min + t_max)
        left = [i for i in indices if timestamps[i] <= mid]
        right = [i for i in indices if timestamps[i] > mid]

        if len(left) == 0 or len(right) == 0:
            ranked = sorted(indices, key=lambda i: scores[i], reverse=True)
            return ranked[:budget]

        left_budget = budget // 2
        right_budget = budget - left_budget

        # 如果某一边帧数不够，预算让给另一边
        left_budget = min(left_budget, len(left))
        right_budget = min(right_budget, len(right))

        remain = budget - left_budget - right_budget
        while remain > 0:
            if len(left) - left_budget > len(right) - right_budget and left_budget < len(left):
                left_budget += 1
            elif right_budget < len(right):
                right_budget += 1
            elif left_budget < len(left):
                left_budget += 1
            remain -= 1

        out = []
        out.extend(self._recursive_select(left, scores, timestamps, left_budget, depth + 1))
        out.extend(self._recursive_select(right, scores, timestamps, right_budget, depth + 1))
        return out