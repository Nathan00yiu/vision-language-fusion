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

Vision-language fusion classification framework built with **PyTorch**, **OpenCLIP**, **Linear Discriminant Analysis (LDA)**, **Gradio**, and **Docker**.

## Features
- **Zero-Shot & LDA Classification (`src/engine.py`, `app.py`)**: Classifies images against arbitrary text prompts using OpenCLIP (`ViT-B-32-quickgelu`) and optionally applies a trained LDA pattern classifier.
- **LDA Pattern Analysis (`src/analytics.py`)**: Fits Linear Discriminant Analysis on visual embeddings or user-uploaded CSV feature tables to classify patterns, compute explained variance ratios, quantify variable relationships, and render 2D LDA projections.
- **Benchmarking (`src/benchmark.py`)**: Evaluates zero-shot Top-1 accuracy and LDA separability on **Caltech-101** and **MVTec AD** (10,000+ images across both benchmarks).
- **Training Stack (`src/train.py`)**: Trains a PyTorch linear-probe classification head and fits an `LDAPatternClassifier` on OpenCLIP embeddings.
- **Containerized & CI/CD Ready (`Dockerfile`, `.github/workflows/deploy.yml`)**: Runs tests, builds the Docker image, and deploys to Hugging Face Spaces on `main`.

## Usage

### Run the Gradio Demo
```bash
python app.py
```

### Run Benchmarks (Caltech-101 & MVTec AD)
```bash
python -m src.benchmark --dataset all
# Or with a local MVTec AD directory:
python -m src.benchmark --dataset all --mvtec-dir /path/to/mvtec_anomaly_detection
```

### Train Linear Probe + LDA Head
```bash
python -m src.train --dataset caltech101 --max-samples 1000 --epochs 15
```

### Docker
```bash
docker build -t vision-language-fusion .
# Inference server (Hugging Face Spaces / Render)
docker run -p 7860:7860 vision-language-fusion
# Training / Benchmarking inside the same container
docker run --rm vision-language-fusion python -m src.train --max-samples 500
docker run --rm vision-language-fusion python -m src.benchmark --dataset caltech101 --max-samples 500
```
