"""Benchmark evaluation pipeline for Caltech-101 and MVTec AD datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision.datasets import Caltech101, ImageFolder

from src.engine import VisionLanguageFusionEngine


CALTECH101_SAMPLE_CLASSES: tuple[str, ...] = (
    "airplane",
    "camera",
    "chair",
    "dolphin",
    "elephant",
    "laptop",
    "motorbikes",
    "watch",
)

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


@dataclass(frozen=True)
class BenchmarkResult:
    """Evaluation summary for a benchmark dataset run."""

    dataset_name: str
    num_images: int
    num_classes: int
    top1_accuracy: float
    macro_f1: float
    per_class_accuracy: dict[str, float]


def evaluate_image_samples(
    engine: VisionLanguageFusionEngine,
    images: Sequence[Image.Image],
    true_labels: Sequence[str],
    candidate_labels: Sequence[str],
    dataset_name: str = "custom",
    batch_size: int = 32,
) -> BenchmarkResult:
    """Evaluate zero-shot classification accuracy over a collection of PIL images."""
    if len(images) != len(true_labels):
        raise ValueError("images and true_labels must have the same length.")
    if not images:
        raise ValueError("images must not be empty.")

    labels_list = list(candidate_labels)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels_list)}

    text_emb = engine.encode_text_prompts(labels_list)
    image_emb = engine.encode_images(images, batch_size=batch_size)
    logits = 100.0 * (image_emb @ text_emb.T)
    pred_indices = torch.argmax(logits, dim=-1).detach().cpu().numpy()
    preds = [labels_list[int(i)] for i in pred_indices]

    top1 = float(accuracy_score(true_labels, preds))
    macro_f1 = float(f1_score(true_labels, preds, average="macro", zero_division=0))

    per_class: dict[str, float] = {}
    y_arr = np.asarray(true_labels)
    p_arr = np.asarray(preds)
    for cls in sorted(set(true_labels)):
        if cls in label_to_idx:
            mask = y_arr == cls
            per_class[cls] = round(float(np.mean(p_arr[mask] == y_arr[mask])), 4)

    return BenchmarkResult(
        dataset_name=dataset_name,
        num_images=len(images),
        num_classes=len(labels_list),
        top1_accuracy=round(top1, 4),
        macro_f1=round(macro_f1, 4),
        per_class_accuracy=per_class,
    )


def load_imagefolder_subset(
    root_dir: str | Path,
    max_images: int | None = None,
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Load images and labels from a standard ImageFolder directory (Caltech-101 / MVTec)."""
    dataset = ImageFolder(root=str(root_dir))
    classes = list(dataset.classes)
    images: list[Image.Image] = []
    labels: list[str] = []

    limit = len(dataset) if max_images is None else min(max_images, len(dataset))
    for idx in range(limit):
        path, target = dataset.samples[idx]
        with Image.open(path) as img:
            images.append(img.convert("RGB"))
        labels.append(classes[target])

    return images, labels, classes


def load_caltech101_dataset(
    root_dir: str | Path = "data",
    download: bool = True,
    max_images: int | None = None,
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Download (if needed) and load Caltech-101 via torchvision."""
    root_path = Path(root_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    dataset = Caltech101(root=str(root_path), download=download)
    categories = [str(c) for c in dataset.categories]

    images: list[Image.Image] = []
    labels: list[str] = []
    total = len(dataset)
    if max_images is None or max_images >= total:
        indices = list(range(total))
    else:
        # Spread samples evenly across the ordered dataset so multiple classes are included
        indices = np.linspace(0, total - 1, num=max_images, dtype=int).tolist()

    for idx in indices:
        img, target = dataset[idx]
        images.append(img.convert("RGB"))
        label_idx = int(target[0]) if isinstance(target, (tuple, list)) else int(target)
        labels.append(categories[label_idx])

    present_classes = sorted(set(labels))
    return images, labels, present_classes


def load_hf_dataset(
    repo_id: str,
    split: str = "train",
    image_col: str = "image",
    label_col: str = "label",
    max_images: int | None = None,
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Download and load an image classification dataset from Hugging Face Hub."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split=split)
    if max_images is not None:
        ds = ds.select(range(min(max_images, len(ds))))

    if image_col not in ds.column_names:
        for candidate in ("image", "img"):
            if candidate in ds.column_names:
                image_col = candidate
                break
    if label_col not in ds.column_names:
        for candidate in ("label", "labels", "fine_label", "category"):
            if candidate in ds.column_names:
                label_col = candidate
                break

    label_feature = ds.features.get(label_col)
    names = getattr(label_feature, "names", None)

    images: list[Image.Image] = []
    labels: list[str] = []
    for row in ds:
        img = row[image_col]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        images.append(img.convert("RGB"))
        raw_lbl = row[label_col]
        if names is not None and isinstance(raw_lbl, int):
            labels.append(str(names[raw_lbl]))
        else:
            labels.append(str(raw_lbl))

    present_classes = sorted(set(labels))
    return images, labels, present_classes


def run_benchmark(
    dataset_name: str,
    data_dir: str | Path | None = None,
    max_images: int | None = None,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    output_json: str | Path | None = None,
    download: bool = True,
    hf_repo: str | None = None,
) -> BenchmarkResult:
    """Run zero-shot evaluation on Caltech-101, a Hugging Face dataset, or ImageFolder."""
    name_lower = dataset_name.lower().strip()
    if name_lower == "caltech101":
        images, labels, classes = load_caltech101_dataset(
            root_dir=data_dir or "data",
            download=download,
            max_images=max_images,
        )
    elif hf_repo:
        images, labels, classes = load_hf_dataset(
            repo_id=hf_repo,
            max_images=max_images,
        )
    elif data_dir is not None:
        images, labels, classes = load_imagefolder_subset(data_dir, max_images=max_images)
    else:
        raise ValueError(
            f"Provide data_dir, --dataset caltech101, or --hf-repo to evaluate {dataset_name}."
        )

    engine = VisionLanguageFusionEngine(model_name=model_name, pretrained=pretrained)
    result = evaluate_image_samples(
        engine=engine,
        images=images,
        true_labels=labels,
        candidate_labels=classes,
        dataset_name=dataset_name,
    )

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot benchmark on Caltech-101, Hugging Face, or ImageFolder.")
    parser.add_argument("--dataset", default="caltech101", help="Dataset name (caltech101, mvtec, or custom).")
    parser.add_argument("--data-dir", default="data", help="Local dataset cache or ImageFolder directory.")
    parser.add_argument("--hf-repo", default=None, help="Optional Hugging Face dataset repo ID.")
    parser.add_argument("--max-images", type=int, default=200, help="Maximum images to evaluate.")
    parser.add_argument("--output-json", default="artifacts/benchmark_results.json", help="Output JSON path.")
    parser.add_argument("--no-download", action="store_true", help="Disable automatic dataset download.")
    args = parser.parse_args()

    result = run_benchmark(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        max_images=args.max_images,
        output_json=args.output_json,
        download=not args.no_download,
        hf_repo=args.hf_repo,
    )
    print(
        f"Benchmark [{result.dataset_name}] images={result.num_images} classes={result.num_classes} "
        f"top1_acc={result.top1_accuracy:.4f} macro_f1={result.macro_f1:.4f}"
    )


if __name__ == "__main__":
    main()
