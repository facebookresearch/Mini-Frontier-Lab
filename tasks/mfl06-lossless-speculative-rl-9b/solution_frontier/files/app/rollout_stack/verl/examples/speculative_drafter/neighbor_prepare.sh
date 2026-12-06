#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd);work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2
python3 "$src/neighbor_data.py" "$work_dir" --fit
python3 "$src/neighbor_data.py" "$work_dir"
