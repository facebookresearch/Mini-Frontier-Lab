#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd); work_dir=${BUILD_DIR:-/app/work}
data_dir="$work_dir/boundary"; dest="$data_dir/data/trajectories"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 python3 "$src/native_basis.py" "$work_dir" 768
pids=()
for r in {0..7};do python3 "$src/join_bank.py" "$data_dir" "$r" > "$work_dir/logs/boundary_join_$r.log" 2>&1 & pids+=($!);done
rc=0;for pid in "${pids[@]}";do wait "$pid" || rc=1;done;[ "$rc" -eq 0 ]
pids=()
python3 "$src/lookup.py" "$work_dir" --data "$dest" --output "$data_dir/lookup" --anchors "$data_dir/anchors" \
  > "$work_dir/logs/boundary_lookup.log" 2>&1 & pids+=($!)
for r in {0..7};do
 (
  export CUDA_VISIBLE_DEVICES=$r
  python3 "$src/features.py" "$r" "$work_dir" --data "$dest" --output "$data_dir/features" --anchors "$data_dir/anchors" --latent --native-adapter --also-full-taps
 ) > "$work_dir/logs/boundary_features_$r.log" 2>&1 &
 pids+=($!)
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done
[ "$rc" -eq 0 ]
CUDA_VISIBLE_DEVICES=0 python3 "$src/neighbor_data.py" "$work_dir" --dataset "$data_dir"
