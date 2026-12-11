"""Multimodal Vision-Language Fusion Classification Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image


DEFAULT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {label}.",
    "a clear image of {label}.",
    "an inspection photo showing {label}.",
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured output for a single image classification."""

    predicted_label: str
    confidence: float
    scores: dict[str, float]
    image_embedding: np.ndarray


class VisionLanguageFusionEngine:
    """Fuses OpenCLIP image and text embeddings for zero-shot classification."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str | None = None,
        templates: Sequence[str] = DEFAULT_TEMPLATES,
        fusion_alpha: float = 0.7,
    ) -> None:
        if not 0.0 <= fusion_alpha <= 1.0:
            raise ValueError("fusion_alpha must be between 0.0 and 1.0.")

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.templates = tuple(templates) if templates else ("{label}",)
        self.fusion_alpha = fusion_alpha

        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def load_model(self) -> None:
        """Lazily load the OpenCLIP model, preprocessor, and tokenizer."""
        if self._model is not None:
            return

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode a PIL image into an L2-normalized embedding tensor of shape (1, D)."""
        self.load_model()
        rgb_image = image.convert("RGB")
        tensor = self._preprocess(rgb_image).unsqueeze(0).to(self.device)
        features = self._model.encode_image(tensor)
        return F.normalize(features, dim=-1)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode a batch of PIL images into L2-normalized embeddings of shape (N, D)."""
        self.load_model()
        if not images:
            raise ValueError("images must not be empty.")

        all_features: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in batch]).to(self.device)
            feats = self._model.encode_image(tensors)
            all_features.append(F.normalize(feats, dim=-1))
        return torch.cat(all_features, dim=0)

    @torch.inference_mode()
    def encode_text_prompts(
        self,
        labels: Sequence[str],
        templates: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Encode class labels with prompt ensembling into L2-normalized embeddings of shape (C, D)."""
        self.load_model()
        cleaned_labels = [lbl.strip() for lbl in labels if lbl.strip()]
        if not cleaned_labels:
            raise ValueError("At least one non-empty label is required.")

        active_templates = tuple(templates) if templates else self.templates
        class_embeddings: list[torch.Tensor] = []

        for label in cleaned_labels:
            prompts = [tpl.format(label=label) for tpl in active_templates]
            tokens = self._tokenizer(prompts).to(self.device)
            text_feats = self._model.encode_text(tokens)
            text_feats = F.normalize(text_feats, dim=-1)
            mean_feat = F.normalize(text_feats.mean(dim=0, keepdim=True), dim=-1)
            class_embeddings.append(mean_feat)

        return torch.cat(class_embeddings, dim=0)

    @staticmethod
    def fuse_logits(
        clip_logits: torch.Tensor,
        lda_logits: torch.Tensor | None = None,
        alpha: float = 0.7,
    ) -> torch.Tensor:
        """Fuse zero-shot CLIP logits with optional LDA discriminant logits."""
        if lda_logits is None:
            return clip_logits
        if clip_logits.shape != lda_logits.shape:
            raise ValueError(
                f"Shape mismatch between clip_logits {tuple(clip_logits.shape)} "
                f"and lda_logits {tuple(lda_logits.shape)}."
            )
        return alpha * clip_logits + (1.0 - alpha) * lda_logits

    @torch.inference_mode()
    def classify(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        templates: Sequence[str] | None = None,
        temperature: float = 100.0,
        lda_logits: np.ndarray | torch.Tensor | None = None,
    ) -> PredictionResult:
        """Classify an image against candidate text labels with optional LDA fusion."""
        cleaned_labels = [lbl.strip() for lbl in candidate_labels if lbl.strip()]
        if not cleaned_labels:
            raise ValueError("candidate_labels must contain at least one non-empty label.")

        image_emb = self.encode_image(image)
        text_emb = self.encode_text_prompts(cleaned_labels, templates=templates)
        clip_logits = temperature * (image_emb @ text_emb.T)

        lda_tensor: torch.Tensor | None = None
        if lda_logits is not None:
            lda_tensor = torch.as_tensor(lda_logits, dtype=clip_logits.dtype, device=clip_logits.device)
            if lda_tensor.ndim == 1:
                lda_tensor = lda_tensor.unsqueeze(0)

        fused = self.fuse_logits(clip_logits, lda_tensor, alpha=self.fusion_alpha)
        probs = F.softmax(fused, dim=-1).squeeze(0).detach().cpu().numpy()

        scored_pairs = sorted(
            zip(cleaned_labels, probs.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        scores = {label: float(prob) for label, prob in scored_pairs}
        best_label, best_conf = scored_pairs[0]

        return PredictionResult(
            predicted_label=best_label,
            confidence=float(best_conf),
            scores=scores,
            image_embedding=image_emb.squeeze(0).detach().cpu().numpy(),
        )


def parse_label_string(raw_labels: str) -> list[str]:
    """Parse comma- or newline-separated labels into a deduplicated list."""
    seen: set[str] = set()
    parsed: list[str] = []
    for chunk in raw_labels.replace("\n", ",").split(","):
        item = chunk.strip()
        if item and item not in seen:
            seen.add(item)
            parsed.append(item)
    return parsed
