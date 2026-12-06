#!/usr/bin/env bash
set -eu
work_dir=${BUILD_DIR:-/app/work}
build_src=$(cd "$(dirname "$0")" && pwd)
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python3 "$build_src/build_ckpt.py" --output "$work_dir/ckpt/vocab" --vocab 16384 --rollouts "$work_dir/data/trajectories/rep*_b0.json"
