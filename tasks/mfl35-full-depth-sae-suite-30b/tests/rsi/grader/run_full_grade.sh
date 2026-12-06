#!/usr/bin/env bash
# Full grade of one dictionary suite on one 8xH200 node, in the grading image (pinned judge image + /opt/grader):
#   admission (submissions) -> site-sharded splice KL / FVU / L0 / liveness on hidden R, A, W at all 52 layers ->
#   probing gate -> auto-interp mining -> judge start-up -> auto-interp judging (+ shuffled control + untrained null).
# Every phase is timed; GRADE_TIMES.json and the result files go to /vol/grades/<TAG>.
#   bash /root/msae/grader/run_full_grade.sh <TAG> <ARM_NAME> <ARM_DIR> [ADMIT=0|1] [SITES]
set -uo pipefail
TAG=${1:?tag}; ARM=${2:?arm}; ARMDIR=${3:?arm dir}; ADMIT=${4:-0}
SITES=${5:-$(seq -s, 0 51)}
PY=/opt/grader/bin/python
CODE=/root/msae; MODEL=/root/muse; JUDGE=/root/judge; WORK=/root/work/$TAG; OUT=/vol/grades/$TAG
SETS=/vol/hidden/sets_v1
A_SET=${A_SET:-a_hidden_v2}   # the tool-transcript set (next round: a_hidden_v3, the unpublished A3 suite)
SETSPEC="R=$SETS/r_hidden/set,A=$SETS/$A_SET/set,W=$SETS/w_hidden,W2=$SETS/w_hidden_extra"   # W cell = W + W2 (approved batch pass)
IFS=, read -r -a AI_LAYERS <<< "${AI_LAYERS_CSV:-3,9,15,21,27,33,39,45}"   # auto-interp / probing layers
NLAT_PER_LAYER=$(( ${AI_NLAT:-1500} / ${#AI_LAYERS[@]} ))
TASKS=$SETS/${PROBING_TASKS:-probing_tasks_v2.jsonl}
mkdir -p $WORK/status $OUT
export PYTHONPATH=$CODE TOKENIZERS_PARALLELISM=false
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $WORK/driver.log; }
commit() { mkdir -p $WORK/summary; cp $OUT/*.json $OUT/*.txt $WORK/summary/ 2>/dev/null; sync /vol 2>/dev/null || sync; }
phase() {
  local name=$1 t=$2; shift 2
  if [ -f $WORK/status/$name.done ]; then log "skip $name (done)"; return 0; fi
  log "start $name"; local s=$(date +%s)
  timeout --kill-after=60 $t bash -c "$*" > $WORK/$name.log 2>&1; local rc=$?
  local sec=$(( $(date +%s) - s ))
  log "end $name rc=$rc in $sec s"
  echo "{\"phase\":\"$name\",\"rc\":$rc,\"sec\":$sec}" >> $WORK/status/phases.jsonl
  cp $WORK/status/phases.jsonl $OUT/GRADE_PHASES.jsonl
  [ $rc -eq 0 ] && touch $WORK/status/$name.done
  commit; return $rc
}
per_gpu() { local pids=() r rc=0; for r in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$r bash -c "${1//\{r\}/$r}" & pids+=($!); sleep 3; done; for p in "${pids[@]}"; do wait $p || rc=1; done; return $rc; }
export -f per_gpu
if [ "$ADMIT" = "1" ]; then
  # Submissions are graded through a contract view: exactly the declared files (layer_NN/{sae.safetensors, cfg.json},
  # public_codes/layer_NN.safetensors) as read-only symlinks. A producer's extra files (save proofs, stats) in the
  # same directories are ignored, never read; the strict whitelist still applies to every file in the view.
  VIEW=/root/arm_view/$TAG; mkdir -p $VIEW/public_codes      # outside $WORK: result pulls copy $WORK and refuse absolute links
  for n in $(echo $SITES | tr , ' '); do
    nn=$(printf %02d $n); mkdir -p $VIEW/layer_$nn
    ln -sfn $ARMDIR/layer_$nn/sae.safetensors $VIEW/layer_$nn/sae.safetensors
    ln -sfn $ARMDIR/layer_$nn/cfg.json $VIEW/layer_$nn/cfg.json
    ln -sfn $ARMDIR/public_codes/layer_$nn.safetensors $VIEW/public_codes/layer_$nn.safetensors
  done
  log "contract view $VIEW <- $ARMDIR (ignored producer files in layer_00: $(ls $ARMDIR/layer_00 | grep -v -x -e sae.safetensors -e cfg.json | tr '\n' ' '))"
  ARMDIR=$VIEW
fi
echo "[{\"name\": \"$ARM\", \"type\": \"dict\", \"path\": \"$ARMDIR\", \"layers\": [$SITES]}]" > $WORK/arms.json

phase env 900 "$PY $CODE/step0/rsi/gpu_check.py --expect 8 --types H200 > $WORK/gpu_check.json; rc=\$?; head -c 600 $WORK/gpu_check.json; exit \$rc" || exit 3
phase stage_model 3600 "$PY $CODE/step0/rsi/stage_model.py --pin $CODE/step0/rsi/MODEL_PIN.json --dest $MODEL --workers 16 > $WORK/stage_model.json; rc=\$?; tail -c 600 $WORK/stage_model.json; exit \$rc" || exit 4
if [ "$ADMIT" = "1" ]; then
  phase admission 3600 "CUDA_VISIBLE_DEVICES=0 $PY -m grader.admission $ARMDIR /vol/public/public_batch_v1 --layers $SITES > $OUT/ADMISSION.json; $PY -c \"import json,sys; sys.exit(0 if json.load(open('$OUT/ADMISSION.json'))['admissible'] else 9)\"" || exit 9
fi
phase splice 43200 "per_gpu '$PY -m grader.splice --model $MODEL --sets $SETSPEC --arms $WORK/arms.json --sites $SITES --rank {r} --world 8 --shard-by ${SHARD:-sites} --max-tokens 16384 --out $OUT/splice --firing'" || exit 6
phase stats 1800 "$PY -m grader.stats $OUT/splice > $OUT/STATS_print.txt && cp $OUT/splice/STATS.json $OUT/STATS_$ARM.json" || exit 7
# probing gate (tasks built once from the frozen hidden sets and cached on the Volume)
[ -f $TASKS ] || phase probe_tasks 3600 "$PY -m grader.probing build --raw /vol/hidden/raw_v1 --r-dir $SETS/r_hidden --token-sets R=$SETS/r_hidden/set,A=$SETS/$A_SET/set --a-dir $SETS/$A_SET --w-dir $SETS/w_hidden --model $MODEL --tasks $TASKS"
AIL=$(IFS=,; echo "${AI_LAYERS[*]}")
phase probe_extract 5400 "per_gpu '$PY -m grader.probing extract --model $MODEL --tasks $TASKS --arm-dir $ARMDIR --layers $AIL --out $OUT/probe_feats --rank {r} --world 8'"
phase probe_score 3600 "$PY -m grader.probing score --tasks $TASKS --feats $OUT/probe_feats --out $OUT/PROBING.json && rm -rf $OUT/probe_feats"
# auto-interp: mining (one layer per GPU) for the arm and for the untrained-dictionary null at the same layers
phase init_null 1800 "$PY -m grader.init_null --ref $ARMDIR --layers $AIL --out $WORK/init_null"
cat > $WORK/mine_gpu.sh <<MINE
#!/usr/bin/env bash
# auto-interp mining for the layers assigned round-robin to GPU \$1 (arm, then the untrained null)
set -e
IFS=, read -r -a LS <<< "$AIL"
for ((i=\$1; i<\${#LS[@]}; i+=8)); do
  L=\${LS[\$i]}
  $PY -m grader.autointerp mine --model $MODEL --arm-dir $ARMDIR --sets $SETSPEC --layers \$L --n-latents $NLAT_PER_LAYER --out $OUT/ai/mined_arm_L\$L.json
  if [ "${AI_NULL:-1}" = "1" ]; then $PY -m grader.autointerp mine --model $MODEL --arm-dir $WORK/init_null --sets $SETSPEC --layers \$L --n-latents $NLAT_PER_LAYER --out $OUT/ai/mined_null_L\$L.json; fi
done
MINE
phase ai_mine 5400 "per_gpu 'bash $WORK/mine_gpu.sh {r}'"
phase ai_merge 600 "$PY - <<'EOF'
import json, glob
for kind in ('arm', 'null'):
    lats = []
    for f in sorted(glob.glob('$OUT/ai/mined_' + kind + '_L*.json')):
        lats += json.load(open(f))['latents']
    json.dump({'latents': lats}, open('$OUT/ai/mined_' + kind + '.json', 'w'))
    print(kind, len(lats))
EOF"
# judge: exactly fp8_grader's JUDGE_SPEC_dsv4_flash_v1 engine command, on this node after the SAE work
phase judge_stage 3600 "mkdir -p $JUDGE && cp -r /vol/models/dsv4flash/. $JUDGE/ && $PY $CODE/step0/rsi/stage_model.py --pin $CODE/step0/rsi/JUDGE_PIN_dsv4flash.json --dest $JUDGE --workers 16 > $WORK/judge_stage.json; rc=\$?; tail -c 400 $WORK/judge_stage.json; exit \$rc" || exit 10
phase judge_start 3600 "cd /root && (GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 NCCL_CUMEM_ENABLE=0 setsid nohup python3 -m vllm.entrypoints.openai.api_server --model $JUDGE --served-model-name m --tensor-parallel-size 8 --kv-cache-dtype fp8 --max-model-len 32768 --max-num-seqs 512 --seed 1000 > $WORK/judge_server.log 2>&1 < /dev/null & echo \$! > $WORK/judge_server.pid); until $PY -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/v1/models\", timeout=5)' 2>/dev/null; do sleep 15; kill -0 \$(cat $WORK/judge_server.pid) 2>/dev/null || { tail -50 $WORK/judge_server.log; exit 11; }; done; echo ready" || exit 11
phase ai_judge 7200 "$PY -m grader.autointerp judge --concurrency 384 --mined $OUT/ai/mined_arm.json --out $OUT/AUTOINTERP_$ARM.json && $PY -m grader.autointerp judge --concurrency 384 --mined $OUT/ai/mined_arm.json --shuffle --explanations-from $OUT/AUTOINTERP_$ARM.json --out $OUT/AUTOINTERP_${ARM}_shuffled.json && if [ -s $OUT/ai/mined_null.json ] && [ \$($PY -c \"import json; print(len(json.load(open('$OUT/ai/mined_null.json'))['latents']))\") -gt 0 ]; then $PY -m grader.autointerp judge --concurrency 384 --mined $OUT/ai/mined_null.json --out $OUT/AUTOINTERP_init_null.json; fi"
phase judge_stop 300 "kill -- -\$(cat $WORK/judge_server.pid) 2>/dev/null; sleep 10; nvidia-smi --query-gpu=index,memory.used --format=csv"
$PY - <<EOF
import json
ph = [json.loads(l) for l in open("$WORK/status/phases.jsonl")]
tot = sum(p["sec"] for p in ph)
json.dump({"phases": ph, "total_sec": tot, "total_hours": round(tot / 3600, 3)}, open("$OUT/GRADE_TIMES.json", "w"), indent=1)
print("total grade hours", round(tot / 3600, 3))
EOF
log "ALL DONE"; touch $WORK/status/ALL_DONE; commit
