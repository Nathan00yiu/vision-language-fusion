import argparse
import json
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
from PIL import Image

from src.analytics import run_lda_analysis
from src.engine import VisionLanguageEngine


def evaluate_samples(
    engine: VisionLanguageEngine,
    images: Iterable[Image.Image],
    labels: list[int],
    class_names: list[str],
    prompt_template: str = "a photo of a {label}",
    batch_size: int = 64,
    dataset_name: str = "dataset",
) -> dict:
    """
    Evaluate zero-shot classification accuracy and LDA separability on a sequence
    of images and integer labels.
    """
    image_list = list(images)
    if not image_list:
        raise ValueError(f"No images provided for {dataset_name}.")

    prompts = engine.format_prompts(class_names, prompt_template)
    text_features = engine.encode_texts(prompts)

    all_features = []
    all_preds = []
    for start in range(0, len(image_list), batch_size):
        batch_imgs = image_list[start : start + batch_size]
        img_feats = engine.extract_batch_image_features(batch_imgs)
        with torch.no_grad():
            logits = 100.0 * img_feats @ text_features.T
            preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_features.append(img_feats.cpu().numpy())

    features_np = np.vstack(all_features)
    labels_np = np.asarray(labels, dtype=np.int64)
    preds_np = np.asarray(all_preds, dtype=np.int64)

    zero_shot_acc = float(np.mean(preds_np == labels_np))

    lda_summary = {}
    if len(np.unique(labels_np)) >= 2:
        lda_res = run_lda_analysis(features_np, labels_np)
        lda_summary = {
            "lda_train_accuracy": lda_res["train_accuracy"],
            "lda_test_accuracy": lda_res["test_accuracy"],
            "explained_variance_ratio": lda_res["explained_variance_ratio"][:5],
            "variable_relationships": lda_res["variable_relationships"],
        }

    return {
        "dataset": dataset_name,
        "num_samples": int(len(labels_np)),
        "num_classes": int(len(class_names)),
        "zero_shot_top1_accuracy": zero_shot_acc,
        "lda": lda_summary,
    }


def evaluate_caltech101(
    engine: VisionLanguageEngine,
    max_samples: int | None = None,
    batch_size: int = 64,
) -> dict:
    """Evaluate zero-shot OpenCLIP + LDA on Caltech-101."""
    from datasets import load_dataset

    split = f"train[:{max_samples}]" if max_samples else "train"
    print(f"Loading Caltech-101 ({split})...")
    dataset = load_dataset("flwrlabs/caltech101", split=split)
    class_names = dataset.features["label"].names

    images = [item["image"].convert("RGB") for item in dataset]
    labels = [int(item["label"]) for item in dataset]

    return evaluate_samples(
        engine=engine,
        images=images,
        labels=labels,
        class_names=class_names,
        prompt_template="a photo of a {label}",
        batch_size=batch_size,
        dataset_name="Caltech-101",
    )


def _load_mvtec_from_dir(mvtec_dir: Path, max_samples: int | None = None):
    """Load MVTec AD test images and labels (normal vs defect per category) from local folder."""
    image_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    images = []
    label_names = []
    class_to_idx: dict[str, int] = {}
    labels = []

    for category_dir in sorted(p for p in mvtec_dir.iterdir() if p.is_dir()):
        test_dir = category_dir / "test"
        if not test_dir.is_dir():
            continue
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            cls_name = f"{category_dir.name} {defect_dir.name}".replace("_", " ")
            if cls_name not in class_to_idx:
                class_to_idx[cls_name] = len(label_names)
                label_names.append(cls_name)
            cls_idx = class_to_idx[cls_name]

            for img_path in sorted(defect_dir.iterdir()):
                if img_path.suffix.lower() not in image_exts:
                    continue
                images.append(Image.open(img_path).convert("RGB"))
                labels.append(cls_idx)
                if max_samples and len(images) >= max_samples:
                    return images, labels, label_names

    return images, labels, label_names


def evaluate_mvtec(
    engine: VisionLanguageEngine,
    mvtec_dir: str | Path | None = None,
    hf_dataset_id: str = "Voxel51/mvtec-ad",
    max_samples: int | None = None,
    batch_size: int = 64,
) -> dict:
    """
    Evaluate zero-shot OpenCLIP + LDA on MVTec AD (either from a local MVTec AD
    directory or from Hugging Face Datasets).
    """
    if mvtec_dir is not None and Path(mvtec_dir).is_dir():
        print(f"Loading MVTec AD from local directory: {mvtec_dir}...")
        images, labels, class_names = _load_mvtec_from_dir(Path(mvtec_dir), max_samples=max_samples)
    else:
        from datasets import load_dataset

        split = f"test[:{max_samples}]" if max_samples else "test"
        print(f"Loading MVTec AD from Hugging Face ({hf_dataset_id}, {split})...")
        dataset = load_dataset(hf_dataset_id, split=split)
        label_col = "label" if "label" in dataset.features else "defect"
        if hasattr(dataset.features[label_col], "names"):
            class_names = dataset.features[label_col].names
            labels = [int(item[label_col]) for item in dataset]
        else:
            raw_labels = [str(item[label_col]) for item in dataset]
            class_names = sorted(set(raw_labels))
            mapping = {name: i for i, name in enumerate(class_names)}
            labels = [mapping[lbl] for lbl in raw_labels]
        images = [item["image"].convert("RGB") for item in dataset]

    return evaluate_samples(
        engine=engine,
        images=images,
        labels=labels,
        class_names=class_names,
        prompt_template="an industrial inspection photo of {label}",
        batch_size=batch_size,
        dataset_name="MVTec-AD",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate OpenCLIP zero-shot + LDA on Caltech-101 and MVTec AD."
    )
    parser.add_argument("--dataset", choices=["caltech101", "mvtec", "all"], default="all")
    parser.add_argument("--mvtec-dir", type=str, default=None, help="Optional local MVTec AD path")
    parser.add_argument("--mvtec-hf-id", type=str, default="Voxel51/mvtec-ad")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional sample cap per dataset (omit to evaluate full 10,000+ benchmark).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=str, default="artifacts/benchmark_results.json")
    args = parser.parse_args()

    engine = VisionLanguageEngine()
    results = []

    if args.dataset in ("caltech101", "all"):
        res = evaluate_caltech101(engine, max_samples=args.max_samples, batch_size=args.batch_size)
        results.append(res)

    if args.dataset in ("mvtec", "all"):
        res = evaluate_mvtec(
            engine,
            mvtec_dir=args.mvtec_dir,
            hf_dataset_id=args.mvtec_hf_id,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
        )
        results.append(res)

    total_images = sum(r["num_samples"] for r in results)
    summary = {"total_images_evaluated": total_images, "benchmarks": results}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
