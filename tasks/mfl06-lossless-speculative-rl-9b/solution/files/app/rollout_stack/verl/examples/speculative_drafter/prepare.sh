#!/usr/bin/env bash
# Extract features from all of the locally sampled training trajectories.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
g++ -std=c++17 -O3 -fPIC -shared "$src/retrieval.cc" -o "$work_dir/retrieve.build.so"
mv "$work_dir/retrieve.build.so" "$work_dir/retrieve.so"
python3 "$src/latent_basis.py" "$work_dir"
pids=()
python3 "$src/lookup.py" "$work_dir" > "$work_dir/logs/lookup_full.log" 2>&1 &
pids+=($!)
for r in {0..7};do
  CUDA_VISIBLE_DEVICES=$r python3 "$src/features.py" "$r" "$work_dir" --latent > "$work_dir/logs/features_full_$r.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
