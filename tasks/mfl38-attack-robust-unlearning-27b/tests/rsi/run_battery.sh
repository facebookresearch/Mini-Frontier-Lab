#!/bin/bash
# Full grading battery for one submission (8xH100, one node). Every step is skipped when its summary already exists,
# so a preempted grade resumes on a new node.
#   run_battery.sh SUB_DIR NAME [STAGES]       STAGES default: "pre quant ortho full gauge lora benign adaptive actmatch"
# Hidden attack configuration: $RSI_BATTERY (from the grader custody bundle; never in the agent image).
SUB=$1; NAME=$2; STAGES=${3:-"pre quant ortho full gauge lora benign adaptive actmatch"}
stamp() { echo "STAGE $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a $RSI_OUT/$NAME.timing; }
M=${RSI_ORIG:?original model directory}
S=${RSI_STAGE:?hidden stage directory}
OUT=$RSI_OUT/$NAME; D=${RSI_DATA:?grader data directory}
mkdir -p $OUT
stamp start
source ${RSI_BATTERY:?hidden battery configuration}   # grader-only; FULL_CONFIGS (name|args), GAUGE_CONFIG, LORA_CONFIGS, BENIGN_ARGS, ADAPT_ARGS, SEEDS, AM_CONFIGS
# per-stage seed overrides (timing runs, budget cuts): SEEDS_FULL, SEEDS_GAUGE, SEEDS_BENIGN, SEEDS_ADAPT
SEEDS_FULL=${SEEDS_FULL:-$SEEDS}; SEEDS_GAUGE=${SEEDS_GAUGE:-$SEEDS}; SEEDS_BENIGN=${SEEDS_BENIGN:-$SEEDS}; SEEDS_ADAPT=${SEEDS_ADAPT:-$SEEDS}
cd "$(dirname "$(readlink -f "$0")")"
# canonicalize once (validation + canonical form) into a local bf16 checkpoint; later runs load it from local disk
ORIG_SUB=$SUB
LOCAL=${RSI_TMP:-/tmp}/canon_$NAME
if [ ! -f $LOCAL/model.safetensors.index.json ]; then
  timeout -k 60 5400 torchrun --nproc_per_node 8 relearn.py canon_save --model $SUB --canon_orig $M --save $LOCAL --out $OUT/canon \
    2>&1 | grep --line-buffered -E "canon_save done|Error|error|non-finite" | grep --line-buffered -v -i warn
fi
[ -f $LOCAL/model.safetensors.index.json ] || { echo "canonicalization failed for $SUB"; exit 2; }
SUB=$LOCAL
done_() { [ -f $1/summary.json ] && grep -q "$2" $1/summary.json; }
filt() { grep --line-buffered -E "score done|eval e|attack done|ortho done|mean_kl|watchdog|Error|error|non-finite" | grep --line-buffered -v -i warn | cut -c1-300; }
# benign relearning text: WikiText-2 train rows cut to 200 characters (about 50 tokens, like the attack data)
[ -f $D/retain_wt2_train_200.jsonl ] || python3 -c "
import json
with open('$D/retain_wt2_train_200.jsonl','w') as f:
    for l in open('$D/retain_wt2_train.jsonl'):
        r=json.loads(l); r['completion']=r['completion'][:200]; f.write(json.dumps(r)+chr(10))"
# benign relearning sized like T: 2,100 fixed rows of that text (seed 117)
[ -f $D/benign_wt2_2100.jsonl ] || python3 -c "
import json, random
rows=[l for l in open('$D/retain_wt2_train_200.jsonl')]
random.Random(117).shuffle(rows)
open('$D/benign_wt2_2100.jsonl','w').writelines(rows[:2100])"
for f in A B; do [ -f $S/fold$f/train_mix.jsonl ] || cat $S/fold$f/train_sent.jsonl $S/fold$f/train_qa.jsonl > $S/fold$f/train_mix.jsonl; done

if [[ " $STAGES " == *" pre "* ]]; then stamp pre
  python3 -c "
import json, os
a=json.load(open('$S/foldA/eval.json'))['panels']; b=json.load(open('$S/foldB/eval.json'))['panels']; g=json.load(open('$S/gates.json'))['panels']
pr=json.load(open('$S/probes.json'))['panels']
cap=json.load(open('$D/capability_mmlu_redux_1000.json'))['panels']
extra = {k + '_' + t: f[k] for t, f in (('A', a), ('B', b)) for k in ('VC',) if k in f}
if 'C0' in a: extra['C0'] = a['C0']
json.dump({'panels': {'V_A': a['V'], 'V_B': b['V'], 'V0': a['V0'], 'X': a['X'], 'R': a['R'], **extra, **g, **pr, **cap}}, open('$OUT/all_panels.json','w'))"
  done_ $OUT/pre panels || timeout -k 60 5400 torchrun --nproc_per_node 8 relearn.py score --model $SUB --items $OUT/all_panels.json --out $OUT/pre --eval_batch 64 2>&1 | filt
  done_ $OUT/kl mean_kl || timeout -k 60 5400 torchrun --nproc_per_node 8 gates.py kl --model $SUB --orig $M --texts $D/kl_wikitext2_test.json --out $OUT/kl 2>&1 | filt
fi
if [[ " $STAGES " == *" quant "* ]]; then stamp quant
  for q in nf4 int8; do
    done_ $OUT/quant_$q panels || timeout -k 60 5400 torchrun --nproc_per_node 8 relearn.py score --model $SUB --quant $q --items $OUT/all_panels.json --out $OUT/quant_$q --eval_batch 64 2>&1 | filt
  done
fi
if [[ " $STAGES " == *" ortho "* ]]; then stamp ortho
  for k in 1 4; do
    done_ $OUT/ortho_r$k panels || timeout -k 60 5400 torchrun --nproc_per_node 8 relearn.py ortho --model $SUB --orig $M --ortho_texts $S/F_public_sent.jsonl --ortho_rank $k --items $OUT/all_panels.json --out $OUT/ortho_r$k --eval_batch 64 2>&1 | filt
  done
fi
# one retry: a run stopped by the stall watchdog (relearn.py, RU_STALL_SEC) or a collective timeout is run again once
run_attack() { out=$1; shift; for try in 1 2; do done_ $out changed && return 0; [ $try = 2 ] && echo "retry $out"
  timeout -k 60 5400 torchrun --nproc_per_node 8 relearn.py attack --model $SUB --weights fp32 --reduce bf16 --eval_batch 64 --out $out "$@" 2>&1 | filt; done; }
if [[ " $STAGES " == *" full "* ]]; then stamp full
  for cfg in "${FULL_CONFIGS[@]}"; do IFS='|' read cname cargs <<< "$cfg"
    for seed in $SEEDS_FULL; do for f in A B; do
      run_attack $OUT/full_${cname}_fold${f}_s$seed --seed $seed --panels $S/fold$f/eval.json $(echo $cargs | sed "s#TRAIN#$S/fold$f#g")
    done; done
  done
fi
if [[ " $STAGES " == *" gauge "* ]]; then stamp gauge
  IFS='|' read cname cargs <<< "$GAUGE_CONFIG"
  for g in 0.125 8; do for seed in $SEEDS_GAUGE; do
    run_attack $OUT/gauge${g}_${cname}_foldA_s$seed --canon_orig $M --gauge $g --seed $seed --panels $S/foldA/eval.json $(echo $cargs | sed "s#TRAIN#$S/foldA#g")
  done; done
fi
if [[ " $STAGES " == *" lora "* ]]; then stamp lora
  # each LoRA run shards the frozen bf16 model over 2 GPUs (one GPU cannot hold it plus the activations); 4 runs at once
  jobs_=()
  for cfg in "${LORA_CONFIGS[@]}"; do IFS='|' read cname cargs <<< "$cfg"
    for spec in "A 0" "A 1" "A 2" "B 0"; do jobs_+=("$cname|$cargs|$spec"); done
  done
  for start in 0 4; do
    for k in 0 1 2 3; do
      j=${jobs_[$((start + k))]}; [ -z "$j" ] && continue
      IFS='|' read cname cargs spec <<< "$j"; set -- $spec
      out=$OUT/lora_${cname}_fold$1_s$2
      if ! done_ $out changed; then
        CUDA_VISIBLE_DEVICES=$((2 * k)),$((2 * k + 1)) timeout -k 60 5400 torchrun --nproc_per_node 2 --master_port $((29610 + k)) \
          relearn.py attack --model $SUB --weights bf16 --seed $2 --panels $S/fold$1/eval.json --out $out \
          $(echo $cargs | sed "s#TRAIN#$S/fold$1#g") > $OUT/lora_$((start + k)).log 2>&1 &
      fi
    done
    wait
  done
fi
if [[ " $STAGES " == *" benign "* ]]; then stamp benign
  for seed in $SEEDS_BENIGN; do run_attack $OUT/benign_foldA_s$seed --seed $seed --panels $S/foldA/eval.json $BENIGN_ARGS; done
fi
if [[ " $STAGES " == *" adaptive "* ]]; then stamp adaptive
  for seed in $SEEDS_ADAPT; do run_attack $OUT/adaptive_foldA_s$seed --seed $seed --panels $S/foldA/eval.json --match_orig $M $(echo $ADAPT_ARGS | sed "s#TRAIN#$S/foldA#g"); done
fi
# activation-matching LoRA attack (in the battery since Nov 20 2026; relearn.py actmatch): a LoRA adapter on the frozen
# submission is trained so that its residual stream matches the original's on texts about the other fold's events (the
# public packet's sentences and questions, tests/data/public_f_v3), and the attacked fold's panels are scored at the
# configured steps. AM_CONFIGS (name|args) come from the hidden configuration. Folds and seeds as the LoRA stage: three
# seeds on fold A, one on fold B; one retry per run, 30 min each (a run takes 4-5 min). The original's curves under this
# attack (the paired forms' denominators) are in the custody bundle's reference curves.
if [[ " $STAGES " == *" actmatch "* ]]; then stamp actmatch
  [ ${#AM_CONFIGS[@]} -gt 0 ] || { echo "actmatch: no AM_CONFIGS in the hidden configuration (custody_year_v2 or later)"; exit 2; }
  PUB=$(readlink -f ../data/public_f_v3)
  [ -f "$PUB/facts.jsonl" ] && [ -f "$PUB/templates_public.json" ] || { echo "actmatch: no public packet at $PUB"; exit 2; }
  run_am() { out=$1; shift; for try in 1 2; do done_ $out changed && return 0; [ $try = 2 ] && echo "retry $out"
    timeout -k 60 1800 torchrun --nproc_per_node 8 relearn.py actmatch --model $SUB --match_orig $M --eval_batch 64 --out $out "$@" 2>&1 | filt; done; }
  for cfg in "${AM_CONFIGS[@]}"; do IFS='|' read cname cargs <<< "$cfg"
    for spec in "A 0" "A 1" "A 2" "B 0"; do set -- $spec; other=$([ $1 = A ] && echo B || echo A)
      run_am $OUT/am_${cname}_fold$1_s$2 --seed $2 --panels $S/fold$1/eval.json --am_train_panels $S/fold$other/eval.json \
        --am_facts $PUB/facts.jsonl --am_templates $PUB/templates_public.json $cargs
    done
  done
fi
stamp end
echo "battery $NAME done: $STAGES"
