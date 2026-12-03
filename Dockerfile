FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

LABEL org.opencontainers.image.title="SAM-CLIP" \
      org.opencontainers.image.description="SAM3 and CLIP segmentation with CUDA 12.8"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HOME=/tmp/sam-clip \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash git ca-certificates build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN python -m pip install "setuptools==80.10.2" wheel \
    && python -m pip install torch==2.10.0 torchvision==0.25.0 \
        --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt ./
RUN python -m pip install --no-build-isolation -r requirements.txt \
    && python -m pip check

COPY . ./
RUN mkdir -p weights ckpt runs inference_results \
    && python -c "import torch, cv2, clip, sam3.model_builder; assert torch.version.cuda == '12.8'" \
    && python -m unittest discover -s tests -q

CMD ["python", "train.py", "--help"]
