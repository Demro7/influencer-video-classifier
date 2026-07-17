# ==========================================================================
# Influencer Classifier — Production Dockerfile
# ==========================================================================
# Multi-stage build:
#   Stage 1: Install Python dependencies (cached layer)
#   Stage 2: Copy application code
#
# GPU Support: Uses the official PyTorch CUDA runtime image.
# CPU Fallback: All models auto-detect device via torch.cuda.is_available().
# ==========================================================================

FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime AS base

# Prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# --------------------------------------------------------------------------
# System dependencies
# --------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --------------------------------------------------------------------------
# Python dependencies (cached unless requirements.txt changes)
# --------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------------------------------
# Application code
# --------------------------------------------------------------------------
COPY . .

# Ensure required directories exist
RUN mkdir -p temp_uploads output \
    vision/weights \
    vision/models \
    audio/models \
    models

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
# Disable Python output buffering for real-time log visibility
ENV PYTHONUNBUFFERED=1
# Disable OpenCV GUI threading (headless server)
ENV OPENCV_IO_ENABLE_OPENEXR=0
# Torch hub cache inside the container
ENV TORCH_HOME=/app/.cache/torch

# --------------------------------------------------------------------------
# Health check
# --------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import requests; r = requests.get('http://localhost:8001/health'); exit(0 if r.status_code == 200 else 1)" \
    || exit 1

# --------------------------------------------------------------------------
# Expose & Run
# --------------------------------------------------------------------------
EXPOSE 8001

CMD ["uvicorn", "api:app", \
     "--host", "0.0.0.0", \
     "--port", "8001", \
     "--no-access-log", \
     "--workers", "1", \
     "--timeout-keep-alive", "120"]
