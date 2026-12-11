"""Training and calibration utilities for Vision-Language + LDA fusion."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from src.analytics import LDAPatternAnalyzer, LDAReport
from src.benchmark import load_caltech101_dataset, load_hf_dataset, load_imagefolder_subset
from src.engine import VisionLanguageFusionEngine


def fit_fusion_lda(
    engine: VisionLanguageFusionEngine,
    images: Sequence[Image.Image],
    labels: Sequence[str],
    batch_size: int = 32,
) -> tuple[LDAPatternAnalyzer, LDAReport]:
    """Extract OpenCLIP image embeddings and fit an LDA classifier on top."""
    embeddings = engine.encode_images(images, batch_size=batch_size).detach().cpu().numpy()
    feature_names = [f"clip_dim_{i}" for i in range(embeddings.shape[1])]
    analyzer = LDAPatternAnalyzer(solver="svd")
    report = analyzer.fit(embeddings, labels, feature_names=feature_names)
    return analyzer, report


def save_lda_checkpoint(analyzer: LDAPatternAnalyzer, output_path: str | Path) -> Path:
    """Persist a fitted LDAPatternAnalyzer to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(analyzer, fh)
    return path


def load_lda_checkpoint(checkpoint_path: str | Path) -> LDAPatternAnalyzer:
    """Load a fitted LDAPatternAnalyzer from disk."""
    with Path(checkpoint_path).open("rb") as fh:
        return pickle.load(fh)


def _generate_synthetic_images(num_per_class: int = 8) -> tuple[list[Image.Image], list[str]]:
    """Generate small synthetic RGB images for quick end-to-end smoke training."""
    rng = np.random.default_rng(42)
    class_colors = {
        "normal_part": np.array([40, 180, 70], dtype=np.int16),
        "scratch_defect": np.array([200, 60, 50], dtype=np.int16),
        "contamination": np.array([60, 80, 210], dtype=np.int16),
    }
    images: list[Image.Image] = []
    labels: list[str] = []
    for label, base in class_colors.items():
        for _ in range(num_per_class):
            noise = rng.integers(-25, 26, size=(64, 64, 3), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            images.append(Image.fromarray(arr, mode="RGB"))
            labels.append(label)
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit OpenCLIP + LDA fusion classifier on a dataset.")
    parser.add_argument(
        "--dataset",
        choices=["caltech101", "hf", "imagefolder", "synthetic"],
        default=None,
        help="Dataset source. Use 'caltech101' or 'hf' to download automatically.",
    )
    parser.add_argument("--data-dir", default=None, help="Local dataset cache or ImageFolder directory.")
    parser.add_argument("--hf-repo", default=None, help="Hugging Face dataset repo ID (when --dataset hf).")
    parser.add_argument("--synthetic", action="store_true", help="Run with synthetic images instead of a local dataset.")
    parser.add_argument("--output", default="artifacts/lda_fusion.pkl", help="Output checkpoint path.")
    parser.add_argument("--model-name", default="ViT-B-32", help="OpenCLIP backbone name.")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k", help="OpenCLIP pretrained tag.")
    parser.add_argument("--max-images", type=int, default=200, help="Maximum number of images to load.")
    args = parser.parse_args()

    if args.synthetic or args.dataset == "synthetic":
        images, labels = _generate_synthetic_images()
    elif args.dataset == "caltech101":
        images, labels, _ = load_caltech101_dataset(
            root_dir=args.data_dir or "data",
            download=True,
            max_images=args.max_images,
        )
    elif args.dataset == "hf":
        if not args.hf_repo:
            parser.error("--hf-repo is required when --dataset hf is selected.")
        images, labels, _ = load_hf_dataset(repo_id=args.hf_repo, max_images=args.max_images)
    elif args.data_dir:
        data_path = Path(args.data_dir)
        if not data_path.exists():
            parser.error(
                f"Dataset directory not found: '{args.data_dir}'. "
                "Pass --dataset caltech101 to download Caltech-101 automatically, "
                "--dataset hf --hf-repo <repo> for Hugging Face, or --synthetic."
            )
        images, labels, _ = load_imagefolder_subset(data_path, max_images=args.max_images)
    else:
        parser.error("Provide --dataset caltech101, --dataset hf --hf-repo <repo>, --data-dir <path>, or --synthetic.")

    engine = VisionLanguageFusionEngine(model_name=args.model_name, pretrained=args.pretrained)
    analyzer, report = fit_fusion_lda(engine, images, labels)
    saved = save_lda_checkpoint(analyzer, args.output)
    print(
        f"Saved LDA fusion checkpoint to {saved} "
        f"(samples={report.n_samples}, classes={report.n_classes}, train_acc={report.train_accuracy:.4f})"
    )


if __name__ == "__main__":
    main()
