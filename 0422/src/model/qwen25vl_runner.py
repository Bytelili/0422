from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoProcessor

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError as e:
    raise ImportError(
        "Cannot import Qwen2_5_VLForConditionalGeneration. "
        "Please install a recent transformers version."
    ) from e

try:
    from qwen_vl_utils import process_vision_info
except ImportError as e:
    raise ImportError(
        "Cannot import process_vision_info from qwen_vl_utils. "
        "Please install qwen-vl-utils."
    ) from e


def _resolve_torch_dtype(dtype_str: str):
    dtype_str = str(dtype_str).lower()
    if dtype_str == "auto":
        return "auto"
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if dtype_str == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype_str}")


def _to_file_uri(path: str) -> str:
    return Path(path).resolve().as_uri()


class Qwen25VLRunner:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        torch_dtype: str = "auto",
        device_map: str = "auto",
        attn_implementation: Optional[str] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        max_new_tokens: int = 32,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> None:
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p

        resolved_dtype = _resolve_torch_dtype(torch_dtype)

        model_kwargs = {
            "torch_dtype": resolved_dtype,
            "device_map": device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **model_kwargs,
        )
        self.model.eval()

        processor_kwargs = {}
        if min_pixels is not None:
            processor_kwargs["min_pixels"] = int(min_pixels)
        if max_pixels is not None:
            processor_kwargs["max_pixels"] = int(max_pixels)

        self.processor = AutoProcessor.from_pretrained(
            model_path,
            **processor_kwargs,
        )

    def build_messages(
        self,
        frame_paths: List[str],
        prompt: str,
    ):
        if len(frame_paths) == 0:
            raise ValueError("frame_paths is empty")

        for p in frame_paths:
            if not Path(p).exists():
                raise FileNotFoundError(f"Selected frame not found: {p}")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": [_to_file_uri(p) for p in frame_paths],
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ]
        return messages

    @torch.no_grad()
    def generate_raw_text(
        self,
        frame_paths: List[str],
        prompt: str,
    ) -> str:
        messages = self.build_messages(frame_paths=frame_paths, prompt=prompt)

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        if self.device_map == "auto":
            # 让 HF 自动分配设备时，inputs 先不整体强制搬运
            pass
        else:
            inputs = inputs.to(self.device)

        generate_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
        }
        if self.do_sample:
            generate_kwargs["temperature"] = self.temperature
            generate_kwargs["top_p"] = self.top_p

        generated_ids = self.model.generate(
            **inputs,
            **generate_kwargs,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output_text.strip()

    def parse_option_letter(self, text: str) -> Optional[str]:
        """
        尽量从模型输出里抽出 A/B/C/D。
        """
        if not text:
            return None

        # 强匹配：只输出一个字母
        stripped = text.strip().upper()
        if stripped in {"A", "B", "C", "D"}:
            return stripped

        # 常见模式
        patterns = [
            r"^\s*([ABCD])[\.\)\:\s]*$",
            r"ANSWER\s*[:：]\s*([ABCD])",
            r"OPTION\s*[:：]?\s*([ABCD])",
            r"\b([ABCD])\b",
        ]

        for pat in patterns:
            match = re.search(pat, stripped)
            if match:
                return match.group(1)

        return None

    def predict_option(
        self,
        frame_paths: List[str],
        prompt: str,
    ) -> dict:
        raw_text = self.generate_raw_text(frame_paths=frame_paths, prompt=prompt)
        pred_letter = self.parse_option_letter(raw_text)
        return {
            "raw_text": raw_text,
            "pred_letter": pred_letter,
        }