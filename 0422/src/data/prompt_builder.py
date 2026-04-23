from __future__ import annotations

from typing import Dict, List, Union


def normalize_options(options: Union[List[str], Dict[str, str]]) -> Dict[str, str]:
    """
    统一把 options 转成:
    {
        "A": "...",
        "B": "...",
        "C": "...",
        "D": "..."
    }
    """
    if isinstance(options, dict):
        # 常见情况：{"A": "...", "B": "...", ...}
        normalized = {}
        for key, value in options.items():
            k = str(key).strip().upper().replace(".", "")
            if k in {"A", "B", "C", "D"}:
                normalized[k] = str(value).strip()
        if normalized:
            return normalized

    if isinstance(options, list):
        letters = ["A", "B", "C", "D"]
        normalized = {}
        for i, item in enumerate(options[:4]):
            normalized[letters[i]] = str(item).strip()
        if normalized:
            return normalized

    raise ValueError(f"Unsupported options format: {options}")


def build_mc_prompt(question: str, options: Union[List[str], Dict[str, str]]) -> str:
    """
    构造一个干净的 Video QA 多选题 prompt。
    先不要引入过多 prompt engineering，保持稳定。
    """
    opts = normalize_options(options)

    option_lines = [f"{k}. {v}" for k, v in opts.items()]
    option_text = "\n".join(option_lines)

    prompt = (
        "You are given video frames and a multiple-choice question.\n"
        "Choose the single best answer based on the video.\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{option_text}\n\n"
        "Answer with only the option letter (A, B, C, or D)."
    )
    return prompt