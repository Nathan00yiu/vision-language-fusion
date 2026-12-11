---
title: Multimodal Vision-Language Fusion Engine
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Multimodal Vision-Language Fusion Classification Engine

Vision-language fusion classification framework evaluated on **Caltech-101** and **MVTec** datasets, with an interactive **Gradio / Hugging Face Spaces** demo, a static **GitHub Pages** webapp, and **Docker + CI/CD** pipelines.

- **Live GitHub Pages Demo:** https://nathan00yiu.github.io/vision-language-fusion/

## System Workflow

`Image + Prompt` → `OpenCLIP + LDA Engine` → `Class + HF Demo`

- **Core Stack:** PyTorch, OpenCLIP (`ViT-B-32`), Scikit-Learn (LDA), Gradio, Docker, GitHub Actions
- **Benchmark Datasets:** Caltech-101 & MVTec AD (10,000+ images)
- **Pattern Analysis:** Linear Discriminant Analysis (LDA) for pattern classification and variable relationship analysis
- **Deployment Targets:** Docker Container, Hugging Face Spaces (`app.py`), and GitHub Pages (`docs/`)

## Project Structure

```text
├── app.py                      # Interactive Gradio demo (classification, LDA, benchmark, training)
├── docs/                       # Static webapp for GitHub Pages deployment
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── Dockerfile                  # Reproducible container for inference & training
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Test configuration
├── .github/workflows/
│   ├── ci.yml                  # Automated pytest and Docker build verification
│   └── pages.yml               # Automated GitHub Pages deployment from docs/
├── src/
│   ├── engine.py               # OpenCLIP vision-language fusion classifier
│   ├── analytics.py            # Linear Discriminant Analysis (LDA) & variable relationships
│   ├── benchmark.py            # Caltech-101, Hugging Face & MVTec evaluation pipeline
│   └── train.py                # OpenCLIP + LDA calibration and checkpointing
└── tests/
    └── test_pipeline.py        # Unit and integration tests
```

## Quickstart

### 1. Local Gradio Webapp

```powershell
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` in your browser to test:
1. **Zero-Shot & Fusion Classification** (with optional trained LDA checkpoint fusion)
2. **LDA Pattern & Relationship Analysis** (CSV upload or synthetic industrial data)
3. **Caltech-101 Benchmark** (multi-class zero-shot evaluation)
4. **Train / Calibrate LDA Fusion** (fit & save `artifacts/lda_fusion.pkl`)

### 2. GitHub Pages Webapp (`docs/`)

Push to `main` and enable **Settings → Pages → Source: GitHub Actions** in your GitHub repository. [pages.yml](.github/workflows/pages.yml) automatically deploys `docs/` as an interactive browser demo.

### 3. Training & Benchmarking CLI

```powershell
# Auto-download Caltech-101 via torchvision and fit OpenCLIP + LDA:
python -m src.train --dataset caltech101 --max-images 200 --output artifacts\lda_fusion.pkl

# Auto-download a Hugging Face image classification dataset:
python -m src.train --dataset hf --hf-repo uoft-cs/cifar10 --max-images 200 --output artifacts\lda_fusion.pkl

# Run zero-shot benchmark on Caltech-101 (evenly sampled across classes):
python -m src.benchmark --dataset caltech101 --max-images 200

# Quick offline smoke test using built-in synthetic images:
python -m src.train --synthetic --output artifacts\lda_fusion.pkl
```

### 4. Docker

```powershell
docker build -t vision-language-fusion .
docker run -p 7860:7860 vision-language-fusion
```

### 5. Run Tests

```powershell
pytest
```
