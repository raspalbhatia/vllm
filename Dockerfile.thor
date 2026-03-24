# Dockerfile for building vLLM on Jetson AGX Thor (SM110)
#
# Base: NVIDIA-AI-IOT Jetson Thor image (PyTorch 2.10, CUDA 13.0, Triton 3.5.0)
# Patches: SM110 CUTLASS, Mamba/Marlin, aarch64 dep relaxations (already in this branch)
#
# Usage:
#   docker build -f Dockerfile.thor -t vllm-thor:0.18.0 .
#
# NOTE: This Dockerfile assumes the SM110 patches are already applied in the source
# (they are on the thor-* branches). The FlashAttention CMake patch is applied at
# build time from the base image's patch directory.

ARG BASE_IMAGE=ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor
FROM ${BASE_IMAGE}

# Copy our patched source
COPY . /opt/vllm
WORKDIR /opt/vllm

# Clone and patch FlashAttention
RUN FA_COMMIT=$(awk '/GIT_TAG/ {print $2}' cmake/external_projects/vllm_flash_attn.cmake) && \
    git clone --recursive https://github.com/vllm-project/flash-attention.git /opt/vllm-flash-attn && \
    cd /opt/vllm-flash-attn && \
    git checkout ${FA_COMMIT} && \
    git submodule update --init --recursive && \
    git apply /tmp/vllm/patches/vllm-fa/main.diff

# Build environment
ENV VLLM_FLASH_ATTN_SRC_DIR=/opt/vllm-flash-attn \
    USE_CUDNN=1 \
    DG_JIT_USE_NVRTC=1 \
    CUDAARCHS="110;121" \
    TORCH_CUDA_ARCH_LIST="11.0;12.1" \
    MAX_JOBS=10 \
    NVCC_THREADS=2 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.18.0

# Install build deps and build wheel
RUN uv pip install pre-commit nanobind==2.5.0 && \
    uv pip install -r requirements/build.txt && \
    uv build --wheel --no-build-isolation && \
    uv pip install --no-deps dist/vllm*.whl && \
    uv pip install -r requirements/common.txt && \
    uv pip install compressed-tensors "numba>=0.62.0" && \
    rm -rf dist/ build/ .eggs/

# Default command
CMD ["vllm", "serve", "--help"]
