from pathlib import Path
import numpy as np
from PIL import Image
import pytest


def test_format_prompts():
    from src.engine import VisionLanguageEngine

    prompts = VisionLanguageEngine.format_prompts(["cat", "dog"], "a photo of a {label}")
    assert prompts == ["a photo of a cat", "a photo of a dog"]

    prompts_braces = VisionLanguageEngine.format_prompts(["scratch"], "defect: {}")
    assert prompts_braces == ["defect: scratch"]


def test_lda_analysis_and_classifier(tmp_path: Path):
    from src.analytics import LDAPatternClassifier, plot_lda_projection, run_lda_analysis

    rng = np.random.default_rng(0)
    f0 = rng.normal(loc=[2.0, 0.0, 0.0, 0.0], scale=0.2, size=(20, 4))
    f1 = rng.normal(loc=[-2.0, 0.0, 0.0, 0.0], scale=0.2, size=(20, 4))
    f2 = rng.normal(loc=[0.0, 2.0, 0.0, 0.0], scale=0.2, size=(20, 4))
    features = np.vstack([f0, f1, f2]).astype(np.float32)
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)

    res = run_lda_analysis(features, labels)
    assert res["n_samples"] == 60
    assert res["n_classes"] == 3
    assert res["test_accuracy"] >= 0.9
    assert len(res["explained_variance_ratio"]) >= 1
    assert "top_dimensions_per_axis" in res["variable_relationships"]

    clf = LDAPatternClassifier().fit(features, labels, class_names=["a", "b", "c"])
    saved = clf.save(tmp_path / "lda.pkl")
    loaded = LDAPatternClassifier.load(saved)
    pred, scores, coords = loaded.predict(f0[0])
    assert pred == "a"
    assert pytest.approx(sum(scores.values()), rel=1e-5) == 1.0
    assert len(coords) >= 1

    fig = plot_lda_projection(res["transformed_features"], labels, class_names=["a", "b", "c"])
    assert fig is not None


def test_train_fusion_head(tmp_path: Path):
    from src.train import train_fusion_head

    rng = np.random.default_rng(1)
    features = np.vstack(
        [
            rng.normal(loc=1.5, scale=0.3, size=(15, 8)),
            rng.normal(loc=-1.5, scale=0.3, size=(15, 8)),
        ]
    ).astype(np.float32)
    labels = np.array([0] * 15 + [1] * 15)

    metrics = train_fusion_head(
        features=features,
        labels=labels,
        class_names=["normal", "defect"],
        epochs=5,
        batch_size=10,
        output_dir=tmp_path,
    )
    assert metrics["final_train_accuracy"] >= 0.85
    assert (tmp_path / "linear_probe.pt").exists()
    assert (tmp_path / "lda_head.pkl").exists()
    assert (tmp_path / "reference_embeddings.npz").exists()
    assert (tmp_path / "train_metrics.json").exists()


def test_mvtec_local_loader_and_evaluate_samples(tmp_path: Path):
    import torch
    from src.benchmark import _load_mvtec_from_dir, evaluate_samples
    from src.engine import VisionLanguageEngine

    for defect in ("good", "scratch"):
        d = tmp_path / "bottle" / "test" / defect
        d.mkdir(parents=True)
        for i in range(3):
            img = Image.new("RGB", (32, 32), color=(255, 0, 0) if defect == "good" else (0, 0, 255))
            img.save(d / f"{i}.png")

    images, labels, class_names = _load_mvtec_from_dir(tmp_path)
    assert len(images) == 6
    assert set(class_names) == {"bottle good", "bottle scratch"}

    class FakeEngine:
        format_prompts = staticmethod(VisionLanguageEngine.format_prompts)

        def encode_texts(self, prompts):
            return torch.eye(len(prompts), 4)

        def extract_batch_image_features(self, imgs):
            feats = []
            for idx, img in enumerate(imgs):
                r, _, b = img.getpixel((0, 0))
                noise = 0.05 * (idx + 1)
                vec = torch.tensor([1.0 + noise, 0.1, 0.0, 0.0]) if r > b else torch.tensor([0.0, 1.0 + noise, 0.1, 0.0])
                feats.append(vec / vec.norm())
            return torch.stack(feats)

    summary = evaluate_samples(
        engine=FakeEngine(),
        images=images,
        labels=labels,
        class_names=class_names,
        batch_size=2,
        dataset_name="MVTec-Test",
    )
    assert summary["num_samples"] == 6
    assert summary["num_classes"] == 2
    assert "lda" in summary
