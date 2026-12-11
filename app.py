"""Interactive Hugging Face Spaces / Gradio demo for the Multimodal Vision-Language Fusion Engine."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from src.analytics import LDAPatternAnalyzer, generate_synthetic_pattern_dataset
from src.benchmark import (
    CALTECH101_SAMPLE_CLASSES,
    MVTEC_CATEGORIES,
    load_caltech101_dataset,
    run_benchmark,
)
from src.engine import VisionLanguageFusionEngine, parse_label_string
from src.train import _generate_synthetic_images, fit_fusion_lda, load_lda_checkpoint, save_lda_checkpoint

DEFAULT_CHECKPOINT = Path("artifacts/lda_fusion.pkl")


@lru_cache(maxsize=1)
def get_engine() -> VisionLanguageFusionEngine:
    """Lazily instantiate the shared OpenCLIP engine."""
    model_name = os.getenv("OPENCLIP_MODEL", "ViT-B-32")
    pretrained = os.getenv("OPENCLIP_PRETRAINED", "laion2b_s34b_b79k")
    return VisionLanguageFusionEngine(model_name=model_name, pretrained=pretrained)


def classify_image_ui(
    image: Image.Image | None,
    labels_text: str,
    domain_preset: str,
    fusion_alpha: float,
    use_lda_checkpoint: bool = False,
) -> tuple[dict[str, float], str]:
    """Run zero-shot vision-language classification (with optional LDA fusion) from the Gradio UI."""
    if image is None:
        return {}, "Please upload an image to classify."

    labels = parse_label_string(labels_text)
    if not labels:
        if domain_preset == "Caltech-101 Objects":
            labels = list(CALTECH101_SAMPLE_CLASSES)
        elif domain_preset == "MVTec Industrial Defects":
            labels = ["normal good part", "surface scratch defect", "crack defect", "contamination"]
        else:
            return {}, "Please enter at least one candidate class label."

    engine = get_engine()
    engine.fusion_alpha = float(fusion_alpha)

    lda_logits = None
    lda_note = "Zero-shot OpenCLIP only"
    if use_lda_checkpoint and DEFAULT_CHECKPOINT.exists():
        analyzer = load_lda_checkpoint(DEFAULT_CHECKPOINT)
        img_emb = engine.encode_image(image).detach().cpu().numpy()
        raw_scores = analyzer.decision_function(img_emb)[0]
        class_to_score = dict(zip(analyzer._classes, raw_scores.tolist()))
        lda_logits = np.array([class_to_score.get(lbl, 0.0) for lbl in labels], dtype=np.float32)
        lda_note = f"Fused with LDA checkpoint (`{DEFAULT_CHECKPOINT}`)"
    elif use_lda_checkpoint:
        lda_note = "LDA checkpoint not found (running zero-shot OpenCLIP only)"

    result = engine.classify(image=image, candidate_labels=labels, lda_logits=lda_logits)
    summary = (
        f"**Predicted Class:** `{result.predicted_label}`  \n"
        f"**Confidence:** `{result.confidence:.2%}`  \n"
        f"**Mode:** {lda_note}  \n"
        f"**Backbone:** `{engine.model_name}` (`{engine.pretrained}`)"
    )
    return result.scores, summary


def run_lda_analysis_ui(
    csv_file: str | None,
    target_column: str,
    n_samples: int,
):
    """Run Linear Discriminant Analysis on uploaded CSV data or synthetic industrial patterns."""
    if csv_file is not None:
        df = pd.read_csv(csv_file)
        if target_column not in df.columns:
            target_column = str(df.columns[-1])
        labels = df[target_column].astype(str).tolist()
        features = df.drop(columns=[target_column]).select_dtypes(include=["number"])
        if features.shape[1] < 1:
            raise gr.Error("CSV must contain at least one numeric feature column.")
    else:
        features, labels = generate_synthetic_pattern_dataset(n_samples=int(n_samples))

    analyzer = LDAPatternAnalyzer()
    report = analyzer.fit(features, labels)
    fig = analyzer.plot_projection(features, labels, title="LDA Pattern Separation & Class Clusters")

    summary_md = (
        f"### LDA Pattern Analysis Summary\n"
        f"- **Samples:** {report.n_samples} | **Features:** {report.n_features} | **Classes:** {report.n_classes}\n"
        f"- **Classification Accuracy:** `{report.train_accuracy:.2%}`\n"
        f"- **Fisher Class Separability Ratio:** `{report.fisher_separability:.3f}`\n"
        f"- **Explained Variance Ratio:** `{[round(v, 4) for v in report.explained_variance_ratio]}`"
    )
    return summary_md, fig, report.top_feature_loadings, report.top_variable_correlations


def run_benchmark_ui(max_images: int, data_dir: str) -> tuple[str, pd.DataFrame]:
    """Run zero-shot benchmark evaluation on Caltech-101 from the Gradio UI."""
    result = run_benchmark(
        dataset_name="caltech101",
        data_dir=data_dir.strip() or "data",
        max_images=int(max_images),
        output_json="artifacts/benchmark_results.json",
        download=True,
    )
    summary_md = (
        f"### Benchmark Results (`{result.dataset_name}`)\n"
        f"- **Images Evaluated:** {result.num_images} | **Classes:** {result.num_classes}\n"
        f"- **Top-1 Accuracy:** `{result.top1_accuracy:.2%}`\n"
        f"- **Macro F1:** `{result.macro_f1:.4f}`\n"
        f"- **Saved Report:** `artifacts/benchmark_results.json`"
    )
    per_class_df = pd.DataFrame(
        [{"class": k, "accuracy": v} for k, v in result.per_class_accuracy.items()]
    )
    return summary_md, per_class_df


def run_training_ui(source: str, max_images: int, output_path: str) -> str:
    """Fit OpenCLIP + LDA fusion classifier and save checkpoint from the Gradio UI."""
    if source == "Caltech-101 (data/caltech101)":
        images, labels, _ = load_caltech101_dataset(
            root_dir="data",
            download=True,
            max_images=int(max_images),
        )
    else:
        images, labels = _generate_synthetic_images(num_per_class=max(4, int(max_images) // 3))

    engine = get_engine()
    analyzer, report = fit_fusion_lda(engine, images, labels)
    saved = save_lda_checkpoint(analyzer, output_path.strip() or str(DEFAULT_CHECKPOINT))
    return (
        f"### Training Complete\n"
        f"- **Checkpoint:** `{saved}`\n"
        f"- **Samples:** {report.n_samples} | **Classes:** {report.n_classes}\n"
        f"- **LDA Train Accuracy:** `{report.train_accuracy:.2%}`\n"
        f"- **Fisher Separability:** `{report.fisher_separability:.3f}`"
    )


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Multimodal Vision-Language Fusion Classification Engine") as demo:
        gr.Markdown(
            "# Multimodal Vision-Language Fusion Classification Engine\n"
            "Fuses **OpenCLIP** image & text embeddings with **Linear Discriminant Analysis (LDA)** "
            "for zero-shot classification, industrial defect inspection, benchmarking, and variable-relationship analysis."
        )

        with gr.Tab("1. Zero-Shot & Fusion Classification"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Input Image")
                    preset = gr.Dropdown(
                        choices=["Custom Prompts", "Caltech-101 Objects", "MVTec Industrial Defects"],
                        value="Caltech-101 Objects",
                        label="Domain Preset",
                    )
                    labels_box = gr.Textbox(
                        label="Candidate Class Prompts (comma or newline separated)",
                        value=", ".join(CALTECH101_SAMPLE_CLASSES),
                        lines=3,
                    )
                    alpha_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.7,
                        step=0.05,
                        label="Vision-Language / LDA Fusion Weight (alpha)",
                    )
                    use_lda_chk = gr.Checkbox(
                        value=False,
                        label="Fuse with trained LDA checkpoint (artifacts/lda_fusion.pkl)",
                    )
                    classify_btn = gr.Button("Classify Image", variant="primary")

                with gr.Column(scale=1):
                    summary_out = gr.Markdown(label="Prediction Summary")
                    label_out = gr.Label(num_top_classes=6, label="Class Probabilities")

            classify_btn.click(
                fn=classify_image_ui,
                inputs=[img_input, labels_box, preset, alpha_slider, use_lda_chk],
                outputs=[label_out, summary_out],
            )

        with gr.Tab("2. LDA Pattern & Relationship Analysis"):
            gr.Markdown(
                "Apply **Linear Discriminant Analysis (LDA)** to classify user data patterns "
                "and quantify variable relationships (discriminant loadings & pairwise correlations)."
            )
            with gr.Row():
                csv_input = gr.File(label="Optional CSV Dataset (numeric features + label column)", file_types=[".csv"])
                target_col = gr.Textbox(value="label", label="Target Label Column Name (for CSV)")
                sample_slider = gr.Slider(60, 360, value=180, step=30, label="Synthetic Sample Count (if no CSV)")
            lda_btn = gr.Button("Run LDA Pattern Analysis", variant="primary")

            lda_summary = gr.Markdown()
            lda_plot = gr.Plot(label="2D LDA Projection")
            with gr.Row():
                loadings_table = gr.Dataframe(label="Top Discriminant Feature Loadings")
                corr_table = gr.Dataframe(label="Strongest Variable Correlations")

            lda_btn.click(
                fn=run_lda_analysis_ui,
                inputs=[csv_input, target_col, sample_slider],
                outputs=[lda_summary, lda_plot, loadings_table, corr_table],
            )

        with gr.Tab("3. Caltech-101 Benchmark"):
            gr.Markdown("Evaluate zero-shot OpenCLIP classification across Caltech-101 categories.")
            with gr.Row():
                bench_max_images = gr.Slider(20, 1000, value=100, step=20, label="Images to Evaluate")
                bench_data_dir = gr.Textbox(value="data", label="Dataset Cache Directory")
            bench_btn = gr.Button("Run Caltech-101 Benchmark", variant="primary")
            bench_summary = gr.Markdown()
            bench_table = gr.Dataframe(label="Per-Class Accuracy")

            bench_btn.click(
                fn=run_benchmark_ui,
                inputs=[bench_max_images, bench_data_dir],
                outputs=[bench_summary, bench_table],
            )

        with gr.Tab("4. Train / Calibrate LDA Fusion"):
            gr.Markdown("Extract OpenCLIP embeddings and fit an LDA classifier checkpoint.")
            with gr.Row():
                train_source = gr.Dropdown(
                    choices=["Caltech-101 (data/caltech101)", "Synthetic Images"],
                    value="Caltech-101 (data/caltech101)",
                    label="Training Data Source",
                )
                train_max_images = gr.Slider(12, 500, value=100, step=20, label="Max Training Images")
                train_output = gr.Textbox(value="artifacts/lda_fusion.pkl", label="Checkpoint Output Path")
            train_btn = gr.Button("Fit & Save LDA Checkpoint", variant="primary")
            train_summary = gr.Markdown()

            train_btn.click(
                fn=run_training_ui,
                inputs=[train_source, train_max_images, train_output],
                outputs=[train_summary],
            )

        with gr.Tab("5. Architecture & Summary"):
            gr.Markdown(
                f"""
### System Workflow
`Image + Prompt` → `OpenCLIP + LDA Engine` → `Class + HF Demo`

### Evaluation & Architecture Summary
| Dimension | Details |
| :--- | :--- |
| **Core Stack** | PyTorch, OpenCLIP, Docker, CI/CD, Hugging Face |
| **Benchmark Datasets** | Caltech-101 & MVTec (10,000+ images) |
| **Pattern Analysis** | Linear Discriminant Analysis (LDA) |
| **Deployment Target** | Docker container & Hugging Face Spaces |

### Supported MVTec Categories
`{", ".join(MVTEC_CATEGORIES)}`
"""
            )

    return demo


if __name__ == "__main__":
    port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    app = build_demo()
    app.launch(server_name="0.0.0.0", server_port=port)
