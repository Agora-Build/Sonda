# syntax=docker/dockerfile:1
ARG RUNTIME_IMAGE=ubuntu:24.04

FROM rust:1.100.1-slim-bookworm AS rust-toolchain
FROM ubuntu:24.04 AS build

ARG LIBTORCH_VARIANT=cpu
ARG CUDAARCHS=86
ENV PATH=/usr/local/cargo/bin:$PATH \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    LIBTORCH=/opt/libtorch \
    LIBTORCH_CXX11_ABI=1

COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates clang cmake curl libclang-dev libsqlite3-dev pkg-config unzip \
    && rm -rf /var/lib/apt/lists/*
RUN if [ "$LIBTORCH_VARIANT" = cu128 ]; then \
        curl -fsSL --retry 3 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb \
        && dpkg -i /tmp/cuda-keyring.deb \
        && apt-get update \
        && apt-get install -y --no-install-recommends \
            cuda-nvcc-12-8=12.8.93-1 cuda-cccl-12-8=12.8.90-1 libcublas-dev-12-8=12.8.4.1-1 \
        && rm -rf /var/lib/apt/lists/* /tmp/cuda-keyring.deb; \
    fi
RUN curl --fail --show-error --silent --location --retry 3 \
    "https://download.pytorch.org/libtorch/${LIBTORCH_VARIANT}/libtorch-shared-with-deps-2.9.0%2B${LIBTORCH_VARIANT}.zip" \
    -o /tmp/libtorch.zip \
    && unzip -q /tmp/libtorch.zip -d /opt \
    && rm /tmp/libtorch.zip

WORKDIR /build
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
RUN if [ "$LIBTORCH_VARIANT" = cu128 ]; then \
        export CUDACXX=/usr/local/cuda-12.8/bin/nvcc CUDAARCHS; \
        export CUDAToolkit_ROOT=/usr/local/cuda-12.8; \
        export RUSTFLAGS="-L native=/usr/local/cuda-12.8/lib64/stubs"; \
        cargo build --locked --release --features cuda \
        && cd /opt/libtorch/lib \
        && ln -s libcublas-*.so.12 libcublas.so.12 \
        && ln -s libcublasLt-*.so.12 libcublasLt.so.12; \
    else \
        cargo build --locked --release; \
    fi

FROM ${RUNTIME_IMAGE} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg libgomp1 libsqlite3-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 sonda \
    && useradd --uid 10001 --gid 10001 --no-create-home sonda \
    && install -d -o sonda -g sonda /data /models

COPY --from=build /opt/libtorch/lib/*.so* /opt/libtorch/lib/
COPY --from=build /build/target/release/sonda /usr/local/bin/sonda
COPY profiles /app/profiles
WORKDIR /app
ENV LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    SONDA_BIND=0.0.0.0:8765 \
    SONDA_DATA=/data \
    SONDA_MODELS=/models \
    SONDA_GPU_LOCK=/data/sonda-gpu.lock \
    SONDA_WHISPER_DEVICE=auto \
    SONDA_UTMOS_DEVICE=auto \
    PYTORCH_NO_CUDA_MEMORY_CACHING=1
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=3s CMD curl --fail --silent http://127.0.0.1:8765/health || exit 1
ENTRYPOINT ["/usr/local/bin/sonda"]
