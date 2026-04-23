from __future__ import annotations

from pathlib import Path
from typing import List

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .base import FrameScorer


class CLIPFrameScorer(FrameScorer):
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.batch_size = batch_size

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _encode_text(self, question: str) -> torch.Tensor:
        text_inputs = self.processor(
            text=[question],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        text_features = self.model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features  # [1, D]

    @torch.no_grad()
    def _encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        image_inputs = self.processor(
            images=images,
            return_tensors="pt",
        )
        image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
        image_features = self.model.get_image_features(**image_inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features  # [B, D]

    def _load_images(self, frame_paths: List[str]) -> List[Image.Image]:
        images = []
        for p in frame_paths:
            path = Path(p)
            if not path.exists():
                raise FileNotFoundError(f"Frame not found: {path}")
            img = Image.open(path).convert("RGB")
            images.append(img)
        return images

    def score(self, question: str, frame_paths: List[str]) -> List[float]:
        if len(frame_paths) == 0:
            return []

        text_feat = self._encode_text(question)  # [1, D]
        scores: List[float] = []

        for start in range(0, len(frame_paths), self.batch_size):
            batch_paths = frame_paths[start : start + self.batch_size]
            batch_images = self._load_images(batch_paths)
            img_feat = self._encode_images(batch_images)  # [B, D]

            # cosine similarity
            sim = torch.matmul(img_feat, text_feat.T).squeeze(-1)  # [B]
            scores.extend(sim.detach().cpu().tolist())

            for img in batch_images:
                img.close()

        return [float(x) for x in scores]