#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
cargo_bin=${CARGO:-$(command -v cargo || printf '%s' "$HOME/.cargo/bin/cargo")}
export LIBTORCH="${LIBTORCH:-$root/.cache/libtorch}"
export LIBTORCH_CXX11_ABI="${LIBTORCH_CXX11_ABI:-1}"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SONDA_MODELS="${SONDA_MODELS:-$root/.cache/rust-models}"
export SONDA_BIND="${SONDA_BIND:-127.0.0.1:8765}"
export PYTORCH_NO_CUDA_MEMORY_CACHING=1

if [[ ! -r "$LIBTORCH/lib/libtorch.so" ]]; then
  printf 'Set LIBTORCH to the LibTorch 2.9.0 directory. See README.md.\n' >&2
  exit 1
fi

features=()
if [[ ${SONDA_CUDA:-0} == 1 ]]; then
  features=(--features cuda)
  export CUDACXX="${CUDACXX:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
  export CUDAARCHS="${CUDAARCHS:-86}"
  export SONDA_WHISPER_DEVICE="${SONDA_WHISPER_DEVICE:-auto}"
  export SONDA_UTMOS_DEVICE="${SONDA_UTMOS_DEVICE:-auto}"
fi

"$cargo_bin" build --locked --release "${features[@]}"
exec "${CARGO_TARGET_DIR:-$root/target}/release/sonda" "$@"
