# AI Image Upscaler - Docker Image (GPU Version)
# Pre-built with all dependencies - no compilation needed on your machine

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    curl \
    git \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# Set working directory
WORKDIR /app

# Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 11.8 (separate to use cache)
RUN pip install --no-cache-dir torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Install core dependencies
# Pin numpy<2 for basicsr/torch compatibility
RUN pip install --no-cache-dir "numpy<2" opencv-python Pillow scipy tqdm requests scikit-learn

# Install basicsr and AI models (pinned for compatibility)
RUN pip install --no-cache-dir basicsr==1.4.2 facexlib gfpgan realesrgan

# Install Gradio and AI animation dependencies
RUN pip install --no-cache-dir gradio transformers accelerate

# Install diffusers for AI video generation (Stable Video Diffusion)
RUN pip install --no-cache-dir diffusers

# Install video generation providers (Replicate, FAL.ai, PiAPI, Kling Official)
RUN pip install --no-cache-dir replicate fal-client PyJWT

# Install codeformer-pip for realistic face enhancement
RUN pip install --no-cache-dir codeformer-pip || echo "CodeFormer optional - will use GFPGAN fallback"

# Copy application code
COPY upscaler_engine.py .
COPY app.py .
COPY ai_animation_engine.py .
COPY ai_video_generator.py .
COPY video_providers.py .
COPY cli.py .
COPY pipeline.py .
COPY test_installation.py .
COPY README.md .

# Create directories for models and data
RUN mkdir -p models inputs outputs

# Expose Gradio port
EXPOSE 7860

# Environment variables for Gradio
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Ultra-aggressive memory optimization for 8GB GPUs
ENV PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64
ENV PYTORCH_NO_CUDA_MEMORY_CACHING=1
ENV CUDA_LAUNCH_BLOCKING=1
ENV CUDA_CACHE_MAXSIZE=134217728
ENV NUMEXPR_MAX_THREADS=4
ENV OMP_NUM_THREADS=4

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

# Default command - run web interface
CMD ["python", "app.py"]
