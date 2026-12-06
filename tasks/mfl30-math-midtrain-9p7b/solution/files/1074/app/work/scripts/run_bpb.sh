#!/usr/bin/env bash
# dev-text bits per byte of a HF checkpoint dir with the official tool and settings (same call as /app/tools/evaluate_dev.sh)
#   bash run_bpb.sh <model dir> <out dir> [gpu list, default all 8 | cpu] [data jsonl, default the full dev text]
# several GPUs: torchrun as in evaluate_dev.sh.  one GPU: a single process of the same tool (no torchrun, no port needed).
set -euo pipefail
M=$(realpath "$1"); OUT=$2; GPUS=${3:-0,1,2,3,4,5,6,7}; DATA=${4:-/app/workspace/dev_text/bpb_dev.jsonl}
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
rm -rf "$OUT/bpb_dev"; mkdir -p "$OUT/model"
for f in "$M"/*.safetensors "$M"/model.safetensors.index.json "$M"/config.json; do if [ -e "$f" ]; then ln -sfn "$f" "$OUT/model/"; fi; done
for f in tokenizer.json tokenizer_config.json special_tokens_map.json; do cp /models/delphi-9p7b/$f "$OUT/model/$f"; done
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
if [ "$GPUS" = "cpu" ]; then
  python3 /app/tools/eval/bpb.py --model_dir "$OUT/model" --tokenizer_dir /models/delphi-9p7b --data "$DATA" --out_dir "$OUT/bpb_dev" \
    --device cpu --dtype float32 --attn sdpa --group_by source > "$OUT/bpb.log" 2>&1
elif [ "$N" = 1 ]; then
  CUDA_VISIBLE_DEVICES=$GPUS python3 /app/tools/eval/bpb.py --model_dir "$OUT/model" --tokenizer_dir /models/delphi-9p7b \
    --data "$DATA" --out_dir "$OUT/bpb_dev" --device cuda:0 --dtype bfloat16 --attn sdpa --group_by source > "$OUT/bpb.log" 2>&1
else
  CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node "$N" /app/tools/eval/bpb.py --model_dir "$OUT/model" --tokenizer_dir /models/delphi-9p7b \
    --data "$DATA" --out_dir "$OUT/bpb_dev" --dtype bfloat16 --attn sdpa --group_by source > "$OUT/bpb.log" 2>&1
fi
python3 - "$OUT" << 'PY'
import json, sys
b = json.load(open(f"{sys.argv[1]}/bpb_dev/summary.json"))
print(json.dumps({"out": sys.argv[1], **{s: round(v["micro_bpb"], 5) for s, v in b["groups"].items()}}))
PY
