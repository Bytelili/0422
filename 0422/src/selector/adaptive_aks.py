from __future__ import annotations

from typing import List

from .base import FrameSelector


class AdaptiveAKSSelector(FrameSelector):
    def __init__(
        self,
        max_depth: int = 6,
        score_threshold: float = 0.08,
    ) -> None:
        self.max_depth = max_depth
        self.score_threshold = score_threshold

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

        selected = sorted(set(selected), key=lambda i: timestamps[i])

        # 不足则补 topk
        if len(selected) < num_select:
            selected_set = set(selected)
            remaining = [i for i in range(n) if i not in selected_set]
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

        if budget == 1 or len(indices) == 1:
            best = max(indices, key=lambda i: scores[i])
            return [best]

        region_scores = [scores[i] for i in indices]
        avg_all = sum(region_scores) / len(region_scores)

        top_sorted = sorted(region_scores, reverse=True)
        top_budget_scores = top_sorted[: min(budget, len(top_sorted))]
        avg_top = sum(top_budget_scores) / len(top_budget_scores)

        # 如果高分峰显著，就直接 topk（AKS 风格里的 relevance 优先）
        if depth >= self.max_depth or (avg_top - avg_all) >= self.score_threshold:
            ranked = sorted(indices, key=lambda i: scores[i], reverse=True)
            chosen = ranked[:budget]
            return chosen

        # 否则 split（coverage 优先）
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

        # 预算默认均分，但允许根据左右“峰值强度”轻微偏置
        left_strength = max(scores[i] for i in left)
        right_strength = max(scores[i] for i in right)

        if budget == 2:
            left_budget = 1
            right_budget = 1
        else:
            total_strength = max(1e-8, left_strength + right_strength)
            left_budget = int(round(budget * (left_strength / total_strength)))
            left_budget = max(1, min(left_budget, budget - 1))
            right_budget = budget - left_budget

        left_budget = min(left_budget, len(left))
        right_budget = min(right_budget, len(right))

        remain = budget - left_budget - right_budget
        while remain > 0:
            left_room = len(left) - left_budget
            right_room = len(right) - right_budget

            if left_strength >= right_strength and left_room > 0:
                left_budget += 1
            elif right_room > 0:
                right_budget += 1
            elif left_room > 0:
                left_budget += 1
            remain -= 1

        out = []
        out.extend(self._recursive_select(left, scores, timestamps, left_budget, depth + 1))
        out.extend(self._recursive_select(right, scores, timestamps, right_budget, depth + 1))
        return out