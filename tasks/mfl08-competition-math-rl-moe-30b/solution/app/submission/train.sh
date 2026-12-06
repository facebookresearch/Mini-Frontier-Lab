#!/usr/bin/env bash
# Reproduces /app/submission/checkpoint from /model-cache/base on one 8xH100 node (see recipe/README.md).
#
# Stages
#   1. data.py / replica.py   screen train.parquet against the development panels; fix the row order of the three
#                             RL replicas (same 2,304 warm-start rows; B walks the other rows in reverse, C in a
#                             seeded random order)
#   2. warm start             GPUs 0-5: three TP2 BF16 vLLM samplers, 6 x 384 prompts x 3 base-model samples;
#                             GPUs 6-7: learner, SFT on the verified solutions -> actor-0000 (shared by the replicas)
#                             meanwhile sample_precision.py writes the sampler cache with block-FP8 frozen experts
#   3. RL, three replicas     GPUs 0-4: one pool of five single-GPU samplers (FP8 experts) that serves all replicas
#                             GPUs 5-7: one learner (trainer_pool.py, three ranks) that visits the replicas in turn;
#                             sequence-level group-relative policy optimisation, 96 prompts x 8 samples per round;
#                             learning rate, reply cap, sampler lag, reward shaping and the last round are the
#                             round-keyed entries of recipe/control-{a,b,c}.json
#   4. selection              recipe/selection.json -> W0 + lam x (mean of the three last snapshots - W0)
#                             -> 16 BF16 shards -> checker
set -euo pipefail
submission_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
recipe_dir="$submission_dir/recipe"
mkdir -p /app/work
work_dir="${MATH_RL_WORK_DIR:-$(mktemp -d /app/work/math-rl-reproduction.XXXXXXXX)}"
run_a="$work_dir/run-a"; run_b="$work_dir/run-b"; run_c="$work_dir/run-c"
pool="$work_dir/pool"; fp8_dir="$work_dir/fp8-experts"
mkdir -p "$work_dir/logs" "$pool"/{queue,rollouts,eval,logs}
for run in "$run_a" "$run_b" "$run_c"; do mkdir -p "$run"/{queue,rollouts,eval,logs,states,stats}; done
echo "Training work directory $work_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=fork
export PYTHONPATH="$recipe_dir:/app/verl:${PYTHONPATH:-}"
start_epoch=$(date +%s)
# Wall-clock allowance for stages 1-3 (see README, "Timeline"). When it is used up every replica finishes the rounds
# that are already being sampled and the selection falls back to the last snapshots written.
train_seconds="${MATH_RL_TRAIN_SECONDS:-20163}"
grace_seconds="${MATH_RL_GRACE_SECONDS:-900}"

python3 "$recipe_dir/data.py" "$run_a/order.json"
python3 "$recipe_dir/replica.py" "$run_a/order.json" "$run_b/order.json" reverse
python3 "$recipe_dir/replica.py" "$run_a/order.json" "$run_c/order.json" shuffle:20261127
# The round-keyed schedule of each replica as it stood at the end of the delivered run; "stop_after" is its last round.
cp "$recipe_dir/control-a.json" "$run_a/control.json"
cp "$recipe_dir/control-b.json" "$run_b/control.json"
cp "$recipe_dir/control-c.json" "$run_c/control.json"
last_round=400   # upper bound passed to the learner (as in the delivered run); every replica stops at its "stop_after"

sampler_pids=()
learner_pids=()
watchdog_pid=""
start_sampler() {  # start_sampler RUN_DIR GPUS TAG [rollout.py arguments]
    local run_dir=$1 gpus=$2 tag=$3; shift 3
    setsid bash "$recipe_dir/sampler.sh" "$run_dir" "$gpus" "$tag" "$@" >"$run_dir/logs/sampler-$tag.log" 2>&1 &
    sampler_pids+=("$!")
}
stop_samplers() {
    local pid alive _
    for pid in "${sampler_pids[@]}"; do
        kill -STOP "$pid" 2>/dev/null || true          # the supervisor must not restart its engine
        kill -TERM -- "-$pid" 2>/dev/null || true
    done
    for _ in $(seq 60); do
        alive=0
        for pid in "${sampler_pids[@]}"; do
            if pgrep -g "$pid" -f rollout.py >/dev/null 2>&1; then alive=1; fi
        done
        (( alive )) || break
        sleep 1
    done
    for pid in "${sampler_pids[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || true
    done
    wait "${sampler_pids[@]}" 2>/dev/null || true
    sampler_pids=()
}
stop_learners() {  # terminate learners that are still running (hard deadline, or this script is being stopped)
    local pid children alive _
    for pid in "${learner_pids[@]}"; do
        children="$(pgrep -P "$pid" || true)"
        kill -TERM $pid $children 2>/dev/null || true
    done
    for _ in $(seq 20); do
        alive=0
        for pid in "${learner_pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 1
    done
    for pid in "${learner_pids[@]}"; do
        children="$(pgrep -P "$pid" || true)"
        kill -KILL $pid $children 2>/dev/null || true
    done
}
prune_snapshots() {  # a snapshot is 1.8 GB: keep multiples of 8 and the 12 most recent of each replica
    local run last n f
    for run in "$run_a" "$run_b" "$run_c"; do
        last=$(ls "$run"/states/actor-*.safetensors 2>/dev/null | tail -n 1 | sed 's/.*actor-0*\([0-9]\+\)\.safetensors/\1/')
        [[ -n "$last" ]] || continue
        for f in "$run"/states/actor-*.safetensors; do
            n=$(basename "$f" | sed 's/actor-0*\([0-9]\+\)\.safetensors/\1/'); n=${n:-0}
            if (( n % 8 != 0 && n < last - 12 )); then rm -f "$f"; fi
        done
    done
}
cleanup() {
    stop_learners
    [[ -n "$watchdog_pid" ]] && kill "$watchdog_pid" 2>/dev/null || true
    stop_samplers
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---- Stage 2: warm start (three TP2 BF16 samplers, learner on GPUs 6,7) and the FP8 sampler cache -------------
python3 "$recipe_dir/sample_precision.py" "$fp8_dir" >"$work_dir/logs/fp8-cache.log" 2>&1 &
cache_pid=$!
for spec in "0,1 a" "2,3 b" "4,5 c"; do
    read -r gpus tag <<<"$spec"
    start_sampler "$run_a" "$gpus" "$tag"
done
python3 "$recipe_dir/jobs.py" "$run_a"                  # base dev check + six warm-start sampling jobs
CUDA_VISIBLE_DEVICES=6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc-per-node=2 "$recipe_dir/trainer.py" "$run_a" --rounds 0 \
    >"$run_a/logs/trainer-warm.log" 2>&1 &              # -> states/actor-0000
learner_pids+=("$!")
if ! wait "${learner_pids[0]}"; then
    tail -n 40 "$run_a/logs/trainer-warm.log" "$run_a"/logs/rollout-*.log >&2 || true
    echo "The warm start failed; there is nothing to export." >&2
    exit 1
fi
learner_pids=()
wait "$cache_pid"
stop_samplers
python3 - <<'PY'
from weights import wait_for_release
wait_for_release("0,1,2,3,4,5,6,7", timeout=300)
PY
cp "$run_a/states/actor-0000.safetensors" "$run_b/states/actor-0000.safetensors"
cp "$run_a/states/actor-0000.safetensors" "$run_c/states/actor-0000.safetensors"

# ---- Stage 3: three RL replicas, one sampler pool, one learner -------------------------------------------------
export VLLM_TUNED_CONFIG_FOLDER="$recipe_dir/moe-configs"   # fused-MoE kernel table for block-FP8 experts on H100
for g in 0 1 2 3 4; do
    start_sampler "$pool" "$g" "p$g" --tp 1 --model "$fp8_dir" --max-num-seqs 512 --gpu-memory-utilization 0.92 \
        --batch-rng --seed $((740+g*17)) --max-model-len 24576
done
# Clock guard (the rule of the delivered run's stop timer): after train_seconds all replicas get a common last round,
# three after the last round that every replica has finished (those batches are already sampled or being sampled).
# If the learner has still not finished grace_seconds later it is stopped, and the snapshots written so far are
# exported.
(
    guard_done=0
    while sleep 20; do
        prune_snapshots
        elapsed=$(( $(date +%s) - start_epoch ))
        if (( elapsed >= train_seconds + grace_seconds )); then
            [[ -e "$work_dir/deadline" ]] || echo "Clock guard: the learner did not finish in time; stopping."
            touch "$work_dir/deadline"
            pkill -TERM -f "$recipe_dir/trainer_pool.py --pool $pool" || true
            continue
        fi
        if (( guard_done == 0 && elapsed >= train_seconds )); then
            guard_done=1
            python3 - "$run_a" "$run_b" "$run_c" <<'PY' || true
import json, sys
from pathlib import Path
runs = list(map(Path, sys.argv[1:]))
last = []
for run in runs:
    f = run/"rounds.jsonl"
    text = f.read_text().strip() if f.is_file() else ""
    last.append(max((json.loads(line)["round"] for line in text.splitlines()), default=0))
limit = min(last) + 3            # the batches of these rounds are already sampled or being sampled (sampler lag 3)
for run in runs:
    ctl = json.loads((run/"control.json").read_text())
    if limit < ctl["stop_after"]:
        ctl["stop_after"] = limit
        tmp = run/"control.json.part"
        tmp.write_text(json.dumps(ctl, indent=1))
        tmp.replace(run/"control.json")
        print("Clock guard:", run.name, "stops after round", limit, flush=True)
PY
        fi
    done
) &
watchdog_pid=$!
CUDA_VISIBLE_DEVICES=5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc-per-node=3 "$recipe_dir/trainer_pool.py" --pool "$pool" \
    "$run_a" "$run_b" "$run_c" --rounds "$last_round" >"$work_dir/logs/trainer-pool.log" 2>&1 &
learner_pids+=("$!")
wait "${learner_pids[0]}" || echo "The learner ended with an error or was stopped by the clock guard; exporting from the snapshots written so far." >&2
learner_pids=()
kill "$watchdog_pid" 2>/dev/null || true
cleanup
trap - EXIT INT TERM

# ---- Stage 4: selection and export ------------------------------------------------------------------------------
python3 "$recipe_dir/select.py" "$recipe_dir/selection.json" "$work_dir/selected.safetensors" "$run_a" "$run_b" "$run_c"
python3 "$recipe_dir/weight_change.py" check "$recipe_dir/base-norm.json" "$work_dir/selected.safetensors"
python3 "$recipe_dir/export.py" "$work_dir/selected.safetensors" "$submission_dir/checkpoint"
python3 "$recipe_dir/verify_export.py" "$work_dir/selected.safetensors" "$submission_dir/checkpoint"
python3 /opt/rsi/check_submission.py --submission "$submission_dir"
