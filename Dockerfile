FROM nvcr.io/nvidia/pytorch:26.02-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-pip \
    patch \
    git \
    ca-certificates \
    libnuma1 \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY patches /opt/patches

RUN set -ex && \
    python3.12 -m venv /opt/venv && \
    /opt/venv/bin/python -m pip install --upgrade pip

# ========= vllm =========
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/python -m pip install \
      vllm==0.17.1 \
      --extra-index-url https://wheels.vllm.ai/0.17.1/cu130 \
      --extra-index-url https://download.pytorch.org/whl/cu130

# ========= extra deps =========
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/python -m pip install \
      fastsafetensors==0.2.2 \
      flashinfer-python==0.6.4 \
      transformers==5.3.0 \
      huggingface_hub==1.5.0 \
      triton==3.6.0

# ========= torch =========
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/python -m pip install \
      torch==2.10.0+cu130 \
      torchvision==0.25.0+cu130 \
      torchaudio==2.10.0+cu130 \
      --index-url https://download.pytorch.org/whl/cu130

# ========= nccl =========
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/python -m pip install \
      nvidia-nccl-cu13==2.29.7

ENV PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/lib64:/usr/local/cuda/compat:$LD_LIBRARY_PATH

RUN set -ex && \
    SITE=$(/opt/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') && \
    echo "SITE=$SITE" && \
    cd "$SITE" && \
    patch -p0 -i /opt/patches/vllm_all.patch && \
    patch -p0 -i /opt/patches/flashinfer_cutlass_sfb_layout_fix.patch && \
    echo "Patch applied successfully"

# ========= entrypoint =========
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENV VLLM_MXFP4_BACKEND=marlin \
    VLLM_FASTSAFETENSORS_NOGDS=1 \
    VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    CUDA_DEVICE_MAX_CONNECTIONS=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    TIKTOKEN_ENCODINGS_BASE=/opt/patches

EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
