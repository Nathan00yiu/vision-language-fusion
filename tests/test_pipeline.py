"""Unit and integration tests for the Multimodal Vision-Language Fusion Engine."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np
import pytest
import torch
from PIL import Image

from app import classify_image_ui, run_benchmark_ui, run_lda_analysis_ui, run_training_ui
from src.analytics import LDAPatternAnalyzer, generate_synthetic_pattern_dataset
from src.benchmark import evaluate_image_samples, load_caltech101_dataset, load_imagefolder_subset
from src.engine import VisionLanguageFusionEngine, parse_label_string
from src.train import fit_fusion_lda, load_lda_checkpoint, save_lda_checkpoint


class _DummyCLIPModel:
    """Lightweight deterministic stand-in for an OpenCLIP model."""

    def __init__(self, embed_dim: int = 16) -> None:
        self.embed_dim = embed_dim

    def eval(self) -> None:
        return None

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        # Deterministic embedding driven by mean pixel intensity per channel
        means = x.mean(dim=(2, 3))
        pad = torch.zeros((batch, self.embed_dim - means.shape[1]), dtype=x.dtype, device=x.device)
        return torch.cat([means, pad], dim=1) + 0.1

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        batch = tokens.shape[0]
        base = tokens[:, : self.embed_dim].float()
        return base + 0.1


def _make_dummy_engine() -> VisionLanguageFusionEngine:
    engine = VisionLanguageFusionEngine(device="cpu")
    engine._model = _DummyCLIPModel(embed_dim=16)
    engine._preprocess = lambda img: torch.from_numpy(
        np.asarray(img.resize((8, 8)), dtype=np.float32).transpose(2, 0, 1) / 255.0
    )
    engine._tokenizer = lambda prompts: torch.stack(
        [
            torch.tensor([((sum(ord(c) for c in p) + i) % 7) + 1 for i in range(16)], dtype=torch.long)
            for p in prompts
        ]
    )
    return engine


def test_parse_label_string_deduplicates_and_strips() -> None:
    parsed = parse_label_string(" airplane , chair\nairplane, watch , ")
    assert parsed == ["airplane", "chair", "watch"]


def test_engine_classify_and_fusion_logits() -> None:
    engine = _make_dummy_engine()
    img = Image.new("RGB", (16, 16), color=(200, 40, 40))
    lda_logits = np.array([1.0, 2.5, -0.5])

    result = engine.classify(
        image=img,
        candidate_labels=["normal part", "scratch defect", "crack defect"],
        lda_logits=lda_logits,
    )

    assert result.predicted_label in result.scores
    assert pytest.approx(sum(result.scores.values()), rel=1e-4) == 1.0
    assert result.image_embedding.shape == (16,)


def test_lda_pattern_analyzer_metrics_and_plot() -> None:
    features, labels = generate_synthetic_pattern_dataset(n_samples=90, n_features=5, seed=7)
    analyzer = LDAPatternAnalyzer()
    report = analyzer.fit(features, labels)

    assert report.n_samples == 90
    assert report.n_features == 5
    assert report.n_classes == 3
    assert report.train_accuracy > 0.85
    assert report.fisher_separability > 1.0
    assert not report.top_feature_loadings.empty
    assert not report.top_variable_correlations.empty

    preds = analyzer.predict(features.iloc[:5])
    probs = analyzer.predict_proba(features.iloc[:5])
    assert len(preds) == 5
    assert probs.shape == (5, 3)

    fig = analyzer.plot_projection(features, labels)
    assert fig is not None


def test_benchmark_imagefolder_and_evaluation(tmp_path: Path) -> None:
    for cls, color in [("good", (20, 180, 20)), ("defect", (180, 20, 20))]:
        cls_dir = tmp_path / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            Image.new("RGB", (16, 16), color=color).save(cls_dir / f"sample_{i}.png")

    images, labels, classes = load_imagefolder_subset(tmp_path)
    assert len(images) == 6
    assert set(classes) == {"good", "defect"}

    engine = _make_dummy_engine()
    res = evaluate_image_samples(
        engine=engine,
        images=images,
        true_labels=labels,
        candidate_labels=classes,
        dataset_name="mvtec_smoke",
    )
    assert res.num_images == 6
    assert res.num_classes == 2
    assert 0.0 <= res.top1_accuracy <= 1.0


def test_train_fit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    engine = _make_dummy_engine()
    images = [
        Image.new("RGB", (16, 16), color=(220, 20, 20)),
        Image.new("RGB", (16, 16), color=(210, 30, 30)),
        Image.new("RGB", (16, 16), color=(20, 220, 20)),
        Image.new("RGB", (16, 16), color=(30, 210, 30)),
    ]
    labels = ["defect", "defect", "good", "good"]

    analyzer, report = fit_fusion_lda(engine, images, labels)
    assert report.n_classes == 2

    ckpt = save_lda_checkpoint(analyzer, tmp_path / "lda.pkl")
    loaded = load_lda_checkpoint(ckpt)
    assert loaded.is_fitted
    assert len(loaded.predict(np.zeros((2, 16)))) == 2


def test_gradio_ui_callbacks_work(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_engine = _make_dummy_engine()
    monkeypatch.setattr("app.get_engine", lambda: dummy_engine)

    img = Image.new("RGB", (16, 16), color=(200, 40, 40))
    scores, summary_cls = classify_image_ui(
        image=img,
        labels_text="normal good part, surface scratch defect",
        domain_preset="Custom Prompts",
        fusion_alpha=0.7,
    )
    assert len(scores) == 2
    assert "Predicted Class:" in summary_cls

    summary, fig, loadings, corrs = run_lda_analysis_ui(csv_file=None, target_column="label", n_samples=90)
    assert "LDA Pattern Analysis Summary" in summary
    assert fig is not None
    assert not loadings.empty
    assert not corrs.empty


def test_gradio_benchmark_and_training_ui(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dummy_engine = _make_dummy_engine()
    monkeypatch.setattr("app.get_engine", lambda: dummy_engine)

    ckpt_path = tmp_path / "ui_lda.pkl"
    train_summary = run_training_ui(
        source="Synthetic Images",
        max_images=12,
        output_path=str(ckpt_path),
    )
    assert "Training Complete" in train_summary
    assert ckpt_path.exists()

    from src.benchmark import BenchmarkResult

    monkeypatch.setattr(
        "app.run_benchmark",
        lambda **kwargs: BenchmarkResult(
            dataset_name="caltech101",
            num_images=20,
            num_classes=4,
            top1_accuracy=0.85,
            macro_f1=0.84,
            per_class_accuracy={"airplane": 0.9, "watch": 0.8},
        ),
    )
    bench_summary, bench_df = run_benchmark_ui(max_images=20, data_dir="data")
    assert "Benchmark Results" in bench_summary
    assert len(bench_df) == 2


def test_load_caltech101_dataset_wrapper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _FakeCaltech:
        def __init__(self, root: str, download: bool = True) -> None:
            self.categories = ["airplane", "watch"]
            self.download = download

        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int):
            return Image.new("RGB", (16, 16), color=(50, 50, 50)), idx % 2

    monkeypatch.setattr("src.benchmark.Caltech101", _FakeCaltech)
    images, labels, classes = load_caltech101_dataset(root_dir=tmp_path, download=True, max_images=3)
    assert len(images) == 3
    assert labels == ["airplane", "watch", "watch"]
    assert classes == ["airplane", "watch"]


def test_github_pages_webapp_assets_exist() -> None:
    docs_dir = Path("docs")
    assert (docs_dir / "index.html").exists()
    assert (docs_dir / "styles.css").exists()
    assert (docs_dir / "app.js").exists()
    assert Path(".github/workflows/pages.yml").exists()
