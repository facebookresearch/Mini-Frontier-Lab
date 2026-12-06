# Exact commands, in order

## A. As the research runs ran them

Each run used one 8-GPU node for models and training, and separate CPU hosts running Docker for the task containers.
Each stage's values per run are in `configs/RUN_SETTINGS.json`. `$K` is a per-run random serving key, never stored.
Per-run values used below:

| run | `$COLLECT_SEED` | `$SFT_SEED` | `$SEED_OFF` |
|---|---|---|---|
| H200 runs 1 / 2 / 3 | 1 / 2 / 3 | 1234 / 1235 / 1236 | 0 / 4 / 8 |
| H100 runs 1 / 2 / 3 | 1 / 2 / 3 | 1234 / 1235 / 1236 | 0 / 4 / 8 |

### Stage 1: collection (teacher as the agent)

```bash
# GPU node: the teacher as the agent, 4 replicas x TP2 (GPU pairs 0-1, 2-3, 4-5, 6-7 -> ports 8000-8003)
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) VLLM_USE_FLASHINFER_SAMPLER=0 NCCL_CUMEM_ENABLE=0 \
  vllm serve /model-cache/teacher --served-model-name student --host 127.0.0.1 --port $((8000+i)) --tensor-parallel-size 2 \
    --api-key "$K" --dtype bfloat16 --language-model-only --gpu-memory-utilization 0.88 --enable-prefix-caching \
    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer --max-model-len 131072 \
    --max-num-seqs 32 --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}' &
done
# Each of 4 CPU hosts (h = 0..3).
# Docker: the scaffold's bootstrap_docker.sh (docker-ce 28.3.3, --registry-mirror=https://mirror.gcr.io --mtu 1460).
# Relay: injects {"chat_template_kwargs": {"reasoning_strength": "medium"}, "top_k": 20}, copy_reasoning on.
python3 cpu_relay.py relay.json &
# Manifest:
#   tasks: FACET cleared order [0,1500) at h::4; seeds: [$COLLECT_SEED]; workers 12;
#   backend eval_backend:LiveOnlineBackend; timeout_override {agent 1800, verifier 600};
#   settings {agent_seconds 1800, step_limit 150, command_seconds 600, verifier_seconds 1800, request_seconds 1500,
#             max_tokens 20480, temperature 1.0, top_p 0.95, control_seconds 600}
ROLLOUT_API_BASE=http://127.0.0.1:18765/v1 ROLLOUT_API_KEY=... python run_eval.py eval_manifest.json
python3 recipe/sft/host_select.py /opt/eval/results /opt/eval/collect_export   # aggregate.py + select_trajectories.py --per-task 1
```

### Stage 2: SFT

```bash
python3 recipe/sft/convert_to_sft.py --selected selected.jsonl --out sft_once.jsonl   # all hosts' selections
# (the research runs also dropped rows matching a held-out text screen: hidden material, not part of the recipe)
cat sft_once.jsonl sft_once.jsonl > sft.jsonl
PYTHONPATH=/opt/sftlib python3 recipe/sft/render.py --data sft.jsonl --tokenizer /model-cache/student \
  --seq-cap 65536 --token-cap 120000000 --out rendered > render.json
PYTHONPATH=/opt/sftlib OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node 8 recipe/sft/train.py --model-dir /model-cache/student --data rendered --out run \
  --lr 1e-5 --min-lr-ratio 0.1 --warmup-frac 0.03 --rows-per-step 32 --weight-decay 0.0 --clip 1.0 --seed $SFT_SEED
# -> run/export (the student's shard layout with the trained tensors)
```

### Stage 3: on-policy distillation from `run/export`

On H100 the trainer stays resident; teacher and student take turns at `--gpu-memory-utilization 0.55`. On H200 all
three are resident, with the teacher at 0.40 and the student at 0.25.

```bash
PYTHONPATH=/opt/sftlib NCCL_CUMEM_ENABLE=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node 8 recipe/opd_train.py --model-dir run/export --serve-dir opd --lr 3e-6 --kl-coef 1.0 \
  --seq-cap 98304 --seed $SFT_SEED --sum-scale 10000 &
# wait for "setup Ns" in the trainer log, then:
student() {   # 8 x TP1 on ports 8000-8007, from the current export
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g vllm serve "$1" --served-model-name student --host 127.0.0.1 --port $((8000+g)) --tensor-parallel-size 1 \
      --api-key "$K" --dtype bfloat16 --language-model-only --gdn-prefill-backend triton --gpu-memory-utilization 0.55 \
      --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --max-model-len 65536 --max-num-seqs 32 --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}' &
  done; }
teacher() {   # 4 x TP2 on ports 8100-8103, scoring only
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) vllm serve /model-cache/teacher --served-model-name teacher --host 127.0.0.1 \
      --port $((8100+i)) --tensor-parallel-size 2 --api-key "$K" --dtype bfloat16 --language-model-only \
      --gpu-memory-utilization 0.55 --no-enable-prefix-caching --max-model-len 98304 --max-num-batched-tokens 2048 \
      --max-num-seqs 16 --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}' &
  done; }
student run/export
for s in $(seq 1 12); do
  # 2 CPU hosts x 16 workers, capture relay in front of the student.
  #   inject {temperature 0.6, top_p 0.95, top_k 0, min_p 0, return_token_ids, return_tokens_as_token_ids, logprobs, top_logprobs 0}
  #   tasks: FACET order [1500+8(s-1), 1500+8s) split h::2; seeds $SEED_OFF+1..$SEED_OFF+4
  #   settings {agent_seconds 1800, step_limit 100, max_tokens 20480, temperature 0.6, top_p 0.95, ...};
  #   backend eval_backend:LiveOnlineBackend
  ROLLOUT_API_BASE=http://127.0.0.1:18765/v1 ROLLOUT_API_KEY=... python run_eval.py eval_manifest.json
  # rows per model call (recipe/build_rows.build), task advantages (cut reply -0.5, tool-less turn -0.5), then:
  stop_student; teacher                                             # H100 only; on H200 the teacher stays up
  VLLM_API_KEY="$K" python3 recipe/score_teacher_xtok.py --model teacher --calls xtok_calls.jsonl --attempts xtok_attempts.jsonl \
    --out scored_slim.jsonl --student-tokenizer /model-cache/student/tokenizer.json \
    --teacher-tokenizer /model-cache/teacher/tokenizer.json --teacher-template /model-cache/teacher/chat_template.jinja \
    --ports 8100 8101 8102 8103 --workers 16 --procs 16
  stop_teacher                                                      # H100 only; on H200, stop the student instead
  # xtok_io.attach + build_rows.chain_rows(seq_cap 98304) + task_adv -> scored.jsonl; one trainer step:
  echo "{\"rows\": \"$PWD/scored.jsonl\", \"export\": true}" > opd/requests/step_$(printf %06d $s).json
  # wait for opd/results/step_<s>.json, then restart the student from opd/exports/step_<s>
  student opd/exports/step_$(printf %06d $s)
done
# early stops (not trained on): median generated tokens per call > 4x step 1's, or cut/overflowed attempts > 25% over 3 steps
```

## B. Replay on one node (the fixed `solution/`, same settings)

```bash
bash /opt/rsi/start_docker.sh   # done by the scripts; solve.sh first writes /etc/docker/daemon.json (mirror.gcr.io, mtu 1460)
python3 solution/collect_local.py --out /app/work/collect --tasks 1500 --cap-seconds 11700 --shards 4       # 48 workers on >= 96 CPUs
python3 solution/sft_local.py --collect /app/work/collect/export --out /app/work/sft --min-rows 32 --seed 1234
python3 solution/opd_local_loop.py --init-model /app/work/sft/run/export --steps 12 --seed-offset 0 --out /app/work/opd \
  --deadline <unix time> --step-reserve 4500
PYTHONPATH=/opt/sftlib python3 solution/reshard.py "$(cat /app/work/opd/FINAL_EXPORT)" /app/submission/checkpoint
# or all of it: SOLVE_HOURS=11.5 COLLECT_HOURS=3.25 OPD_STEPS=12 bash solution/solve.sh
```
