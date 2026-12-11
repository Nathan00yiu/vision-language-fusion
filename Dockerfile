FROM python:3.10-slim

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Memory management flags for PyTorch on low-resource environments
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV VECLIB_MAXIMUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1

RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default to 7860 for Hugging Face Spaces; Render overrides via PORT
ENV PORT=7860
EXPOSE $PORT

# Default entrypoint runs the Gradio inference demo; override CMD for training or benchmarking:
#   docker run --rm <image> python -m src.train --dataset caltech101
#   docker run --rm <image> python -m src.benchmark --dataset all
CMD ["python", "app.py"]
