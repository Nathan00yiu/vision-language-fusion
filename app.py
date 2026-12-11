import json
import os
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd

from src.analytics import LDAPatternClassifier, plot_lda_projection, run_lda_analysis
from src.engine import VisionLanguageEngine

DEFAULT_CLASSES = [
    "airplane",
    "motorcycle",
    "car",
    "face",
    "watch",
    "defective product",
    "normal product",
    "background clutter",
]
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))

_ENGINE: VisionLanguageEngine | None = None


def get_engine() -> VisionLanguageEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = VisionLanguageEngine()
    return _ENGINE


def predict(
    image,
    classes_text: str,
    prompt_template: str = "a photo of a {label}",
    engine_mode: str = "OpenCLIP Zero-Shot",
):
    if image is None:
        return "Please upload an image.", {}, {"status": "No image provided."}

    class_list = [c.strip() for c in classes_text.split(",") if c.strip()]
    if not class_list:
        class_list = DEFAULT_CLASSES

    engine = get_engine()
    top_pred, scores = engine.zero_shot_classify(
        image, class_list, prompt_template=prompt_template or "a photo of a {label}"
    )

    lda_info = {"mode": engine_mode}
    lda_path = ARTIFACTS_DIR / "lda_head.pkl"
    if engine_mode == "OpenCLIP + LDA":
        if lda_path.exists():
            lda_clf = LDAPatternClassifier.load(lda_path)
            feat = engine.extract_image_features(image).cpu().numpy()
            lda_pred, lda_scores, coords = lda_clf.predict(feat)
            lda_info = {
                "mode": "OpenCLIP + LDA",
                "lda_top_prediction": lda_pred,
                "lda_coordinates": [round(float(x), 4) for x in coords[:5]],
                "explained_variance_ratio": [
                    round(float(v), 4) for v in lda_clf.explained_variance_ratio[:5]
                ],
                "lda_top_scores": dict(
                    sorted(lda_scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
                ),
            }
            top_pred = f"{top_pred} (LDA: {lda_pred})"
        else:
            lda_info["note"] = (
                "No trained LDA head found at artifacts/lda_head.pkl. "
                "Run `python -m src.train` to fit an LDA head; showing OpenCLIP zero-shot."
            )

    return top_pred, scores, lda_info


def analyze_user_patterns(csv_file):
    """
    Run LDA on a user-uploaded CSV (with a `label` column and numeric feature columns)
    or generate a 3-class demonstration dataset if no file is provided.
    """
    if csv_file is not None:
        df = pd.read_csv(csv_file.name)
        if "label" not in df.columns:
            raise gr.Error("Uploaded CSV must contain a 'label' column.")
        raw_labels = df["label"].astype(str).tolist()
        class_names = sorted(set(raw_labels))
        label_map = {name: i for i, name in enumerate(class_names)}
        labels = np.array([label_map[lbl] for lbl in raw_labels], dtype=np.int64)
        feature_df = df.drop(columns=["label"]).select_dtypes(include=[np.number])
        if feature_df.empty:
            raise gr.Error("Uploaded CSV must contain numeric feature columns.")
        features = feature_df.to_numpy(dtype=np.float32)
        title = "User Data Pattern LDA Projection"
    else:
        rng = np.random.default_rng(42)
        class_names = ["Normal Pattern", "Surface Defect", "Structural Anomaly"]
        c0 = rng.normal(loc=[1.5, 0.2, -0.5, 0.0, 0.3], scale=0.45, size=(40, 5))
        c1 = rng.normal(loc=[-1.2, 1.4, 0.4, 0.5, -0.2], scale=0.45, size=(40, 5))
        c2 = rng.normal(loc=[0.0, -1.5, 1.2, -0.8, 0.7], scale=0.45, size=(40, 5))
        features = np.vstack([c0, c1, c2]).astype(np.float32)
        labels = np.array([0] * 40 + [1] * 40 + [2] * 40, dtype=np.int64)
        title = "Demo Pattern Analysis (OpenCLIP Feature Space)"

    results = run_lda_analysis(features, labels)
    fig = plot_lda_projection(
        results["transformed_features"],
        labels,
        class_names=class_names,
        title=title,
    )
    summary = {
        "n_samples": results["n_samples"],
        "n_classes": results["n_classes"],
        "train_accuracy": round(results["train_accuracy"], 4),
        "test_accuracy": round(results["test_accuracy"], 4),
        "explained_variance_ratio": [round(v, 4) for v in results["explained_variance_ratio"]],
        "variable_relationships": results["variable_relationships"],
    }
    return fig, summary


def load_benchmark_summary():
    bench_path = ARTIFACTS_DIR / "benchmark_results.json"
    if bench_path.exists():
        return json.loads(bench_path.read_text(encoding="utf-8"))
    return {
        "status": "No benchmark report generated yet.",
        "how_to_run": "python -m src.benchmark --dataset all",
        "supported_datasets": ["Caltech-101 (flwrlabs/caltech101)", "MVTec-AD (HF or local)"],
    }


with gr.Blocks(title="Multimodal Vision-Language Fusion Engine") as demo:
    gr.Markdown(
        "# Multimodal Vision-Language Fusion Classification Engine\n"
        "Zero-shot classification, PyTorch linear-probe training, and Linear Discriminant Analysis (LDA) "
        "powered by **OpenCLIP**."
    )

    with gr.Tab("Zero-Shot & LDA Classification"):
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Input Image")
                classes_in = gr.Textbox(
                    value=", ".join(DEFAULT_CLASSES),
                    label="Classes (Comma Separated)",
                )
                prompt_in = gr.Textbox(
                    value="a photo of a {label}",
                    label="Prompt Template",
                )
                mode_in = gr.Radio(
                    choices=["OpenCLIP Zero-Shot", "OpenCLIP + LDA"],
                    value="OpenCLIP Zero-Shot",
                    label="Engine Mode",
                )
                run_btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                pred_out = gr.Textbox(label="Top Prediction")
                scores_out = gr.Label(label="Confidence Scores")
                lda_out = gr.JSON(label="Engine & LDA Details")

        run_btn.click(
            fn=predict,
            inputs=[img_in, classes_in, prompt_in, mode_in],
            outputs=[pred_out, scores_out, lda_out],
            api_name="classify",
        )

    with gr.Tab("LDA Pattern Analysis"):
        gr.Markdown(
            "Apply **Linear Discriminant Analysis (LDA)** to classify user data patterns and "
            "quantify variable relationships. Upload a CSV with a `label` column and numeric "
            "feature columns, or leave empty to run the built-in pattern demo."
        )
        csv_in = gr.File(label="Optional Labeled Features CSV", file_types=[".csv"])
        lda_btn = gr.Button("Run LDA Pattern Analysis", variant="primary")
        lda_plot = gr.Plot(label="LDA Projection")
        lda_summary = gr.JSON(label="Pattern Classification & Variable Relationships")

        lda_btn.click(
            fn=analyze_user_patterns,
            inputs=[csv_in],
            outputs=[lda_plot, lda_summary],
            api_name="analyze_lda",
        )

    with gr.Tab("Benchmarks & Stack"):
        gr.Markdown(
            "### Evaluation & Architecture\n"
            "- **Core Stack:** PyTorch, OpenCLIP (`ViT-B-32-quickgelu`), scikit-learn LDA, Gradio, Docker\n"
            "- **Benchmarks:** Caltech-101 & MVTec AD (`python -m src.benchmark --dataset all`)\n"
            "- **Training:** Linear-probe + LDA head (`python -m src.train`)"
        )
        refresh_btn = gr.Button("Load Latest Benchmark Report")
        bench_json = gr.JSON(value=load_benchmark_summary, label="Benchmark Results")
        refresh_btn.click(
            fn=load_benchmark_summary,
            inputs=None,
            outputs=[bench_json],
            api_name="benchmark_summary",
        )


if __name__ == "__main__":
    # Hugging Face Spaces defaults to 7860; Render provides PORT
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, strict_cors=False)
