#!/usr/bin/env bash
# Optional offline cache: no checkpoint weights are copied or converted.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MODEL_DIR="${MODEL_DIR:-/model-cache/dsv41-flash-1017}"
out=${PREPARED_DIR:?set PREPARED_DIR to the empty prepared directory}
mem=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
if (( mem>=120000 ));then n=512;role=h200;else n=256;role=h100;fi
mkdir -p "$out/$role" "$out/tmp/home"
export HOME="$out/tmp/home" XDG_CACHE_HOME="$out/tmp/xdg" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT="$out/$role/vllm-cache"
export DG_JIT_CACHE_DIR="$VLLM_CACHE_ROOT/deep_gemm" TRITON_CACHE_DIR="$out/$role/triton-cache" CUDA_CACHE_PATH="$out/tmp/cuda"
# Set these explicitly because prepare.sh and serve.sh may be called from a read-only working directory.
export TORCH_EXTENSIONS_DIR="$out/tmp/extensions" TORCHINDUCTOR_CACHE_DIR="$out/tmp/inductor"
# Triton keys include source location within the Python module. Compile
# against the serving overlay so the key is the one the live worker asks for.
export PYTHONPATH="$here/profiles/$role:$here/python"
export DSV41_OVERLAY_DIR="$out/tmp/source-$role"
if python3 "$here/precompile.py" "$n" 1048576; then
    touch "$out/$role/complete"
else
    # The engine can still compile these unchanged kernels on their first use.
    echo "Could not finish optional kernel preparation; using vLLM runtime compilation." >&2
fi
