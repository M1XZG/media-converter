# ---------------------------------------------------------------------------
# Media Converter — Docker image with FFmpeg + NVIDIA GPU support
#
# GPU support requires:
#   1. NVIDIA drivers on the host
#   2. NVIDIA Container Toolkit installed
#      (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
#   3. Run with: docker compose up  (uses gpu profile automatically)
#      Or:       docker run --gpus all ...
#
# Without a GPU, the container works fine using CPU encoding.
# ---------------------------------------------------------------------------

# CUDA base image pinned to 12.6.3: the tag must stay compatible with the
# NVIDIA driver on the host, because the NVIDIA Container Toolkit refuses to
# start an image whose required CUDA version is newer than the host driver
# supports (e.g. cuda>=13.3 needs a very recent driver). Do not let this drift
# to "latest" via automated bumps — see the ignore rule in .github/dependabot.yml.
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

# Avoid interactive prompts during package install
ENV DEBIAN_FRONTEND=noninteractive

# Install Python, FFmpeg (with NVENC/VAAPI support), and clean up
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        ffmpeg \
        curl \
        unzip \
    && rm -rf /var/lib/apt/lists/*

# yt-dlp requires an external JavaScript runtime for reliable YouTube
# signature and challenge solving. Deno is its recommended/default runtime.
ARG DENO_VERSION=v2.9.7
ENV DENO_INSTALL=/usr/local
RUN curl -fsSL https://deno.land/install.sh | sh -s "${DENO_VERSION}" \
    && deno --version

# Create app directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

# Copy application code
COPY app.py cleanup.py rednote.py ./
COPY templates/ templates/
COPY static/ static/

# Create directories for uploads, converted output, and persistent downloads
RUN mkdir -p uploads converted downloads/youtube

# Expose port
EXPOSE 5000

# Environment defaults
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=5000
ENV CLEANUP_HOURS=24

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# Run the application
CMD ["python3", "app.py"]
