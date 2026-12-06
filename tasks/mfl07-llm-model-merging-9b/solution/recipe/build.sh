#!/bin/bash
# Rebuild the submitted checkpoint from /model-cache (CPU only; about 4 minutes with 10 threads; peak resident memory about 160 GB, most of it the memory-mapped input files).
#   bash /app/submission/recipe/build.sh [OUT_DIR]        (default OUT_DIR: /app/submission/checkpoint)
# Writes exactly: config.json, model.safetensors.index.json, model-0000{1..5}-of-00005.safetensors, then compares
# them with the sha256 sums of the checkpoint that was evaluated and submitted (recipe/SHA256SUMS).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-/app/submission/checkpoint}
A=0.5        # coefficient of the math expert's delta
B=1.25        # coefficient of the instruction-following expert's delta
python3 "$HERE/merge.py" --base /model-cache/base --math /model-cache/experts/math --inst /model-cache/experts/if \
    --out "$OUT" --a "$A" --b "$B" --round stochastic --seed 0 --threads 10 --no-links
rm -f "$OUT/merge_summary.json"            # statistics of the build; a copy is kept in recipe/merge_summary.json
(cd "$OUT" && sha256sum -c "$HERE/SHA256SUMS")
echo "rebuilt $OUT; now run: python3 /opt/rsi/check_submission.py"
