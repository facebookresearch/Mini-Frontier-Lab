#!/usr/bin/env bash
# auto_stage2.sh R: start stage 2 as soon as every cell of the grid has finished stage 1.
# final.py stage2 refuses (exit 1) until then; it names the finalists once and records them.
cd /app/work; source tools/env.sh
R=$1
until python3 tools/final.py stage2 f a:$R b:$R c:$R > logs/stage2.log 2>&1; do sleep 20; done
echo "stage 2 queued at $(date -u +%T)" >> logs/stage2.log
