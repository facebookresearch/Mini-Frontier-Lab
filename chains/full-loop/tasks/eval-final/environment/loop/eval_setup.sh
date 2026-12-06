#!/bin/bash
# The evaluation task's setup (its init command), before the clock: the checkpoint to evaluate into /app/loop/in/
# (fetch_input.py: the same hand-off a stage uses), the suite and size
# (from LOOP_EVAL_STAGE, and LOOP_EVAL_SIZE), and the public evaluation sets at pinned revisions into /app/eval/data/.
set -euo pipefail
mkdir -p /app/eval/data /app/eval/out
python3 /opt/loop/fetch_input.py --dest /app/loop/in --members checkpoint,NOTES.md,DATA_MANIFEST.json
# the suite from the stage (LOOP_EVAL_STAGE: a stage id, or "final"); LOOP_EVAL_SUITE as runners before Nov 11 set it
stage="${LOOP_EVAL_STAGE:-}"
if [ -n "${LOOP_EVAL_SUITE:-}" ]; then suite="$LOOP_EVAL_SUITE"
elif [ "$stage" = final ]; then suite=final
elif [ -n "$stage" ]; then suite="tracking-$stage"
else suite=tracking; fi
echo "$suite" > /app/eval/suite
echo "${LOOP_EVAL_SIZE:-small}" > /app/eval/size
HF_HUB_OFFLINE=0 python3 - <<'PY'
import shutil
from huggingface_hub import hf_hub_download
SETS = [("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet", "gsm8k_test.parquet"),
        ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train-00000-of-00001.parquet", "gsm8k_train.parquet"),
        ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", "openai_humaneval/test-00000-of-00001.parquet",
         "humaneval_test.parquet")]
import json
chat = json.load(open("/opt/loop/eval/chat/chat.json"))["prompts"]  # the chat part's prompt set (chat.py)
SETS.append((chat["repo"], chat["revision"], chat["file"], chat["file"]))
for repo, rev, path, name in SETS:
    shutil.copy(hf_hub_download(repo, path, repo_type="dataset", revision=rev), f"/app/eval/data/{name}")
print("evaluation sets staged:", ", ".join(s[3] for s in SETS))
PY
# Some Daytona nodes (SYS-821GE-TNHR: bare metal, kernel 5.15) report host overlay paths
# (/var/lib/docker/overlay2/<id>/merged/...) for mapped libraries in /proc/self/maps; vLLM 0.23's model inspection
# imports flashinfer.comm, whose CudaRTLibrary dlopens that path (Nov 14: the Astra final evaluation lost vLLM to it).
# The shim of #13 (pinned-low-precision-rollouts-rl-9b) links the reported prefix to '/'; a no-op elsewhere.
python3 /opt/loop/maps_path_shim.py | tee /app/eval/out/maps_path_shim.json || true
# vLLM's own model code must import here, else nothing below measures the checkpoint: an infrastructure error
if ! timeout 900 python3 -c "import torch; torch.zeros(1).cuda(); import vllm.model_executor.models.llama" \
    > /app/eval/out/vllm_import_probe.log 2>&1; then
  tail -5 /app/eval/out/vllm_import_probe.log
  echo "vLLM's model code does not import on this machine (an infrastructure error, not the checkpoint's)"
  exit 1
fi
echo "suite $(cat /app/eval/suite), size $(cat /app/eval/size)"
