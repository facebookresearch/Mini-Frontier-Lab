#!/usr/bin/env bash
# Reproduces /app/submission/checkpoint from /model-cache/start on one 8 x H200 node:
#   1. unpack the frozen terminal task folders (data/terminal_tasks.tar.gz) and start the Docker-free terminal
#      environment server on them (recipe/base/..., /app/rl/envserver)
#   2. GRPO with verl (recipe/run_rl.sh) on the frozen rows of data/train.parquet: $FINAL steps of 54 prompts x 8
#      samples, asynchronous trainer (rollouts that are still running when a step is sampled go on under the new
#      weights; none is dropped for being old); a checkpoint (model weights only) every 5 steps. If step $FINAL is
#      already saved under $WORK the training is skipped; if the script is run again after an interruption, verl's
#      resume_mode=auto starts from the newest saved step (this path was not exercised)
#   3. export step $FINAL to the start checkpoint's exact layout (recipe/export.sh -> checkpoint/)
# The frozen rows were built with recipe/build_data.py from /app/envs and the start checkpoint's screening results
# (recipe/screen.py, recipe/eval/term_agent.py); recipe/README.md, "Training data", has the exact commands.
set -euo pipefail
SUB=$(cd "$(dirname "$0")" && pwd); R=$SUB/recipe
WORK=${WORK:-/app/work/repro}; EXP=${EXP:-mix}; FINAL=${FINAL:-50}; TOTAL=${TOTAL:-$FINAL}
D=$SUB/data
mkdir -p "$WORK" /app/rl/logs
start_envserver() {   # terminal environment server (writes /app/rl/envserver/.url and .token, read by the bash agent loop)
  pkill -f "^/opt/ev/bin/python /app/rl/envserver/rootfs_envserver.py" || true; sleep 2
  for d in /tmp/terminal_sessions/*; do [ -d "$d/root/proc" ] && umount -R "$d/root/proc" 2> /dev/null || true; done
  rm -rf /tmp/terminal_sessions; mkdir -p /tmp/terminal_sessions
  local token; token=$(python3 -c "import secrets; print(secrets.token_hex(16))")
  # 32 GiB of address space per command: the server sets no memory limit by default
  setsid /opt/ev/bin/python /app/rl/envserver/rootfs_envserver.py --tasks "$WORK/terminal_tasks" \
    --rootfs 'nvterm=/opt/rootfs/nvterm_{domain}' --work /tmp/terminal_sessions --port "${ENV_PORT:-8090}" \
    --token "$token" --max-sessions 512 --idle-minutes 20 --mem-limit-mb 32768 > "$WORK/envserver.log" 2>&1 < /dev/null &
  echo "http://127.0.0.1:${ENV_PORT:-8090}" > /app/rl/envserver/.url; (umask 077; echo "$token" > /app/rl/envserver/.token)
  for _ in $(seq 1 60); do curl -sf -m 2 -H "X-Token: $token" "http://127.0.0.1:${ENV_PORT:-8090}/stats" > /dev/null && return 0; sleep 1; done
  echo "terminal env server did not start"; return 1
}
done_step() { [ -f "$WORK/ckpt/$EXP/global_step_$1/actor/model/huggingface/model.safetensors.index.json" ]; }
if ! done_step "$FINAL"; then
  rm -rf "$WORK/terminal_tasks"; mkdir -p "$WORK/terminal_tasks"; tar xzf "$D/terminal_tasks.tar.gz" -C "$WORK/terminal_tasks"
  start_envserver
  DATA=$D OUT=$WORK/ckpt EXP=$EXP STEPS=$TOTAL REWARD_LOG=$WORK/rewards.jsonl \
    EXTRA_ARGS="trainer.v1.trainer_mode=colocate_async trainer.v1.sampler.max_off_policy_strategy=wait ${EXTRA_ARGS:-}" \
    bash "$R/run_rl.sh" 2>&1 | tee -a "$WORK/train.log"
  /workspace/verl/.venv/bin/ray stop --force > /dev/null 2>&1 || true
  pkill -f "^/opt/ev/bin/python /app/rl/envserver/rootfs_envserver.py" || true
fi
done_step "$FINAL"
[ "${NO_EXPORT:-0}" = 1 ] || bash "$R/export.sh" "$WORK/ckpt/$EXP/global_step_$FINAL" "$SUB/checkpoint"
