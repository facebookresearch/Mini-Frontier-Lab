#!/usr/bin/env bash
set -euo pipefail
src=${DRAFTER_SRC:-$(cd "$(dirname "$0")/.." && pwd)}
work_dir=${BUILD_DIR:-/app/work/rebuild};set_dir="$work_dir/extension";out="$set_dir/data/trajectories"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
pids=()
for r in {0..7};do python3 "$src/join_bank.py" "$set_dir" "$r" > "$work_dir/logs/extension_join_$r.log" 2>&1 & pids+=($!);done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done;[ "$rc" -eq 0 ]
python3 "$(dirname "$0")/clear_traces.py" "$set_dir"
pids=()
python3 "$src/lookup.py" "$work_dir" --data "$out" --output "$set_dir/lookup" --anchors "$set_dir/anchors" > "$work_dir/logs/extension_lookup.log" 2>&1 &
pids+=($!)
for r in {0..7};do
 CUDA_VISIBLE_DEVICES=$r python3 "$src/features.py" "$r" "$work_dir" --data "$out" --output "$set_dir/features" --anchors "$set_dir/anchors" --latent --native-adapter --also-full-taps > "$work_dir/logs/extension_features_$r.log" 2>&1 &
 pids+=($!)
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done;[ "$rc" -eq 0 ]
CUDA_VISIBLE_DEVICES=0 python3 "$src/neighbor_data.py" "$work_dir" --dataset "$set_dir"
python3 "$(dirname "$0")/mixture.py" "$work_dir"
