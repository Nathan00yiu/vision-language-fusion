import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.analytics import LDAPatternClassifier, run_lda_analysis
from src.engine import VisionLanguageEngine


class LinearProbeHead(nn.Module):
    """Lightweight PyTorch classification head trained over frozen OpenCLIP embeddings."""

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


def train_fusion_head(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-2,
    output_dir: str | Path = "artifacts",
) -> dict:
    """
    Train both a PyTorch linear-probe head and an LDA pattern classifier on
    extracted OpenCLIP embeddings, and save both artifacts to `output_dir`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    features_t = torch.tensor(features, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(features_t, labels_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LinearProbeHead(in_features=features.shape[1], num_classes=len(class_names))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(batch_y)
            correct += int((logits.argmax(dim=-1) == batch_y).sum().item())
            total += len(batch_y)

        epoch_acc = correct / max(total, 1)
        epoch_loss = total_loss / max(total, 1)
        history.append({"epoch": epoch, "loss": epoch_loss, "accuracy": epoch_acc})

    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": features.shape[1],
            "num_classes": len(class_names),
            "class_names": class_names,
        },
        out_path / "linear_probe.pt",
    )

    lda_summary = run_lda_analysis(features, labels)
    lda_clf = LDAPatternClassifier()
    lda_clf.fit(features, labels, class_names=class_names)
    lda_clf.save(out_path / "lda_head.pkl")

    np.savez(
        out_path / "reference_embeddings.npz",
        features=features,
        labels=labels,
        class_names=np.array(class_names),
    )

    metrics = {
        "final_train_accuracy": history[-1]["accuracy"] if history else 0.0,
        "final_train_loss": history[-1]["loss"] if history else 0.0,
        "lda_train_accuracy": lda_summary["train_accuracy"],
        "lda_test_accuracy": lda_summary["test_accuracy"],
        "lda_explained_variance_ratio": lda_summary["explained_variance_ratio"],
        "num_samples": int(len(labels)),
        "num_classes": int(len(class_names)),
    }
    (out_path / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train OpenCLIP linear probe + LDA head.")
    parser.add_argument("--dataset", choices=["caltech101"], default="caltech101")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    from datasets import load_dataset

    split = f"train[:{args.max_samples}]" if args.max_samples else "train"
    ds = load_dataset("flwrlabs/caltech101", split=split)
    class_names = ds.features["label"].names

    engine = VisionLanguageEngine()
    all_features = []
    all_labels = []

    images = [item["image"].convert("RGB") for item in ds]
    labels = [int(item["label"]) for item in ds]

    for start in range(0, len(images), args.batch_size):
        batch_imgs = images[start : start + args.batch_size]
        feats = engine.extract_batch_image_features(batch_imgs).cpu().numpy()
        all_features.append(feats)
    all_labels = np.array(labels)
    features_np = np.vstack(all_features)

    metrics = train_fusion_head(
        features=features_np,
        labels=all_labels,
        class_names=class_names,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
    )
    print("Training complete:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
