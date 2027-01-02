# Reproducible CUDA Inference Image for Vesuvius Challenge 2027 3D Ink Detection
# Provides Python 3.12 + PyTorch CUDA + zarr>=3.0 + vc-delta3d>=0.1.0 for direct
# single-crop (<= 2.5 mm) inference on .vcd3d.zarr and OME-Zarr CT scroll volumes.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install matching PyTorch + torchvision CUDA wheels inside /opt/venv (avoids Ubuntu 24.04 apt RECORD issues)
# and constrain torch/torchvision so timm never overwrites the cu126 build with a mismatched PyPI wheel.
COPY requirements-infer.txt pyproject.toml ./
RUN python -m pip install --upgrade pip wheel \
    && python -m pip install \
        --index-url https://download.pytorch.org/whl/cu126 \
        "torch>=2.6,<2.9" "torchvision>=0.21,<0.24" \
    && printf "torch>=2.6,<2.9\ntorchvision>=0.21,<0.24\n" > /tmp/torch-constraints.txt \
    && python -m pip install -c /tmp/torch-constraints.txt -r requirements-infer.txt \
    && rm -f /tmp/torch-constraints.txt

COPY LICENSE DATA_AND_WEIGHTS_LICENSE.md README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY configs/ ./configs/

RUN python -m pip install --no-deps -e . \
    && python -c "import torch, torchvision, zarr, vc_delta3d, vesuvius3d; print('OK:', torch.__version__, torchvision.__version__, zarr.__version__)"

ENTRYPOINT ["python", "scripts/infer_volume.py"]
CMD ["--help"]
