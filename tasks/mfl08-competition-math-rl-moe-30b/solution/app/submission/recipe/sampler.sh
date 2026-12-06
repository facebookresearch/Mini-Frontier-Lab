#!/usr/bin/env bash
# Supervise one vLLM sampler: sampler.sh RUN_DIR GPUS TAG [extra rollout.py args]   (TP2 unless "--tp 1" is passed)
# If the engine process dies, its claimed job is returned to the shared queue and the engine restarts.
set -u
run_dir=$1; gpus=$2; tag=$3; shift 3
recipe_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$recipe_dir:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=fork
# Engines that start at the same time can corrupt a shared torch.compile cache; a restarted engine then
# hangs on the checksum error. Every engine compiles its own graphs instead.
export VLLM_DISABLE_COMPILE_CACHE=1
attempt=0
while [[ ! -e "$run_dir/stop-samplers" ]]; do
    attempt=$((attempt+1))
    CUDA_VISIBLE_DEVICES=$gpus python3 -u "$recipe_dir/rollout.py" "$run_dir" --tp 2 "$@" \
        >>"$run_dir/logs/rollout-$tag.log" 2>&1 &
    pid=$!
    wait $pid
    rc=$?
    for claim in "$run_dir"/queue/*.working-$pid; do
        [[ -e "$claim" ]] && mv "$claim" "${claim%.working-$pid}.json"
    done
    echo "sampler $tag pid $pid exited rc=$rc attempt=$attempt $(date -u +%T)" >>"$run_dir/logs/sampler-$tag.supervisor.log"
    [[ $rc -eq 0 ]] && break
    python3 - "$gpus" <<'PY'
import sys
sys.path.insert(0, __import__("os").environ["PYTHONPATH"].split(":")[0])
from weights import wait_for_release
try:
    wait_for_release(sys.argv[1], timeout=120)
except Exception as error:
    print(error)
PY
done
