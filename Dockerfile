# SpaTrackerV2 Inference Server Dockerfile
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    cmake \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install additional server dependencies
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    python-multipart

# Copy the entire project
COPY . .

# Pre-download models during build (optional - can be commented out if models are large)
# This will cache the models in the Docker image
RUN python -c "from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track; VGGT4Track.from_pretrained('Yuxihenry/SpatialTrackerV2_Front')" || true
RUN python -c "from models.SpaTrackV2.models.predictor import Predictor; Predictor.from_pretrained('Yuxihenry/SpatialTrackerV2-Offline')" || true
RUN python -c "from models.SpaTrackV2.models.predictor import Predictor; Predictor.from_pretrained('Yuxihenry/SpatialTrackerV2-Online')" || true

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the server
CMD ["python", "server.py"]





