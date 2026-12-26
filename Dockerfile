FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System libraries required by OpenCV headless/runtime on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY scripts/ scripts/
COPY README.md .

RUN mkdir -p data/sample_videos data/augmented_samples models outputs/alerts

# Default command runs headless smoke test / benchmark check
CMD ["python", "scripts/benchmark.py", "--runs", "10", "--warmup", "3"]
