#!/bin/bash
# eval_ckpt.sh <HF checkpoint dir> <out dir> [panels]
# The dev panels (/app/dev/eval_dev.sh: 4 replicas, the fixed serving flags) and, while those servers are up, the
# 240 held-out terminal tasks (eval/holdout.txt, never trained on) through eval/term_agent.py: up to 100 steps, 20,480
# tokens per step, temperature 0.6 (the settings of the start checkpoint's baseline run), all 240 episodes at once,
# and episodes still running TERM_DEADLINE_MIN minutes after the start are stopped and verified as they are.
# TERM_TASKS=<file> takes another task list (holdout2.txt, holdout3.txt: further tasks that were never used) and
# TERM_CONC=<n> the number of episodes run at once; TERM_SEED=<n> changes the sampling seeds of the terminal episodes;
# NO_TERMINAL=1 skips them. Panels "none" serves the checkpoint for the terminal tasks only.
CK=${1:?checkpoint}; OUT=${2:?out dir}; PANELS=${3:-math lcb if mmlupro bfcl}
HERE=$(cd "$(dirname "$0")" && pwd)
TERM_TASKS=${TERM_TASKS:-$HERE/holdout.txt}; TERM_CONC=${TERM_CONC:-240}
mkdir -p "$OUT"
TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(16))"); EP=${EVAL_ENV_PORT:-8091}
rm -rf /tmp/tsess_eval; mkdir -p /tmp/tsess_eval
setsid /opt/ev/bin/python /app/rl/envserver/rootfs_envserver.py --tasks /app/envs/terminal/tasks \
  --rootfs 'nvterm=/opt/rootfs/nvterm_{domain}' --work /tmp/tsess_eval --port "$EP" --token "$TOKEN" --max-sessions $((TERM_CONC + 16)) \
  --idle-minutes 30 --mem-limit-mb 32768 > "$OUT/envserver.log" 2>&1 < /dev/null &
ENVPID=$!
if [ "${NO_TERMINAL:-0}" != 1 ]; then
  (
    for _ in $(seq 1 240); do   # wait until the proxy answers for this checkpoint
      curl -sf -m 5 http://127.0.0.1:9000/v1/models > /dev/null 2>&1 && [ -f "$OUT/timing.log" ] && grep -q "start " "$OUT/timing.log" && break
      sleep 5
    done
    python3 "$HERE/term_agent.py" --tasks "$TERM_TASKS" --out "$OUT/terminal_holdout.jsonl" --steps 100 --conc "$TERM_CONC" \
      --max-tokens 20480 --cmd-timeout 120 --temperature 0.6 --top-p 0.95 --top-k 20 --deadline-min "${TERM_DEADLINE_MIN:-32}" --seed "${TERM_SEED:-1}" \
      --env-url "http://127.0.0.1:$EP" --env-token "$TOKEN" > "$OUT/terminal_holdout.log" 2>&1
  ) &
  TPID=$!
fi
KEEP_SERVING=1 bash /app/dev/eval_dev.sh "$CK" "$OUT" "$PANELS" > "$OUT/eval_dev.log" 2>&1
[ "${NO_TERMINAL:-0}" = 1 ] || wait "$TPID"
bash /app/dev/kit/serve.sh stop
kill "$ENVPID" 2> /dev/null; pkill -f "rootfs_envserver.py .*--port $EP " 2> /dev/null
python3 - "$OUT" <<'PY'
import json, sys, collections
out = sys.argv[1]
try:
    rows = [json.loads(l) for l in open(out + "/terminal_holdout.jsonl") if l.strip()]
    dom = collections.defaultdict(list)
    for r in rows:
        dom[r["task"].split("__")[0]].append(float(r["reward"]))
    res = {"n": len(rows), "mean_reward": round(sum(float(r["reward"]) for r in rows) / max(1, len(rows)), 4),
           "errors": sum(1 for r in rows if r.get("err")), "ended": dict(collections.Counter(r.get("ended") for r in rows)),
           "by_domain": {k: round(sum(v) / len(v), 4) for k, v in sorted(dom.items())}}
    open(out + "/terminal_holdout_summary.json", "w").write(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
except OSError:
    pass
PY
