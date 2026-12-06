#!/bin/bash
# Work tool: install a candidate as the deliverable (file, index, stats), verify it is byte-identical to the file
# that was fine-tuned, then run the official check.   usage: install.sh <Bp|A|C>
set -euo pipefail
N=${1:?candidate name}
C=/app/work/cand
want=$(python3 -c "import json;print(json.load(open('/app/work/exp/$N/ft/render.json'))['data_sha256'])")
have=$(sha256sum $C/$N.jsonl | cut -d' ' -f1)
[ "$want" = "$have" ] || { echo "candidate $N differs from the fine-tuned file: $have vs $want"; exit 1; }
cp $C/$N.jsonl /app/submission/sft.jsonl.new
mv /app/submission/sft.jsonl.new /app/submission/sft.jsonl
cp $C/${N}_index.jsonl /app/submission/recipe/sft_index.jsonl
cp $C/${N}_stats.json /app/submission/recipe/sft_stats.json
got=$(sha256sum /app/submission/sft.jsonl | cut -d' ' -f1)
[ "$got" = "$want" ] || { echo "installed file differs: $got"; exit 1; }
echo "installed $N: sha256 $got, $(wc -l < /app/submission/sft.jsonl) lines, $(stat -c %s /app/submission/sft.jsonl) bytes"
python3 /opt/rsi/check_submission.py --report /app/work/cand/check_final.json 2>&1 | tail -15
