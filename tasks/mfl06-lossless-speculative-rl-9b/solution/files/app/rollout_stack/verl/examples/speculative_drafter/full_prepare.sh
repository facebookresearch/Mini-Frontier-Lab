#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd);work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 python3 "$src/native_basis.py" "$work_dir" 768
pids=()
for r in {0..7};do
 CUDA_VISIBLE_DEVICES=$r python3 "$src/full_features.py" "$r" "$work_dir" --native > "$work_dir/logs/full_features_$r.log" 2>&1 &
 pids+=($!)
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "$rc"
