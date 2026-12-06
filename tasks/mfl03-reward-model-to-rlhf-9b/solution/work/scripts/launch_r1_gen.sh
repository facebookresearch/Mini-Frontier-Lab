#!/bin/bash
cd /app/work
GPUS="2 3 4 5 6 7" bash scripts/gen_all.sh /model-cache/qwen35_9b data/r1_prompts.jsonl data/r1_gen.jsonl 8 --save_ids 1 --temp 0.8 --top_p 0.95 --max_tokens 4096 --max_model_len 8192 --max_num_seqs 512
