"""Install one real step-60 export and the logs of the run that produced it."""
import argparse
import json
import math
import os
import pathlib
import shutil
import uuid
import yaml

BASE = pathlib.Path("/model-cache/base")
SRC = pathlib.Path("/app/rl_stack/verl")
F = {"schema_version":1, "task_id":"pinned-low-precision-rollouts-with-four-update-staleness",
     "task_version":"1", "base_model":"Qwen/Qwen3.5-9B-Base",
     "base_model_revision":"68c46c4b3498877f3ef123c856ecfde50c39f404",
     "checkpoint_dir":"/app/submission/checkpoint","framework_dir":"/app/submission/framework",
     "run_dir":"/app/submission/run","train_script":"/app/submission/train.sh"}
TRAIN = '''#!/usr/bin/env bash
# Train from the pristine model. Ray inherits the delivered framework via PYTHONPATH.
# Usage: /app/submission/train.sh [FRESH_WORK_DIR]
set -euo pipefail
SUB=$(cd "$(dirname "$0")" && pwd)
mkdir -p /app/work
OUT=${1:-$(mktemp -d /app/work/reproduce.XXXXXXXX)}
mkdir -p "$OUT"
if [ -e "$OUT/RUN_CONFIG.json" ] || [ -e "$OUT/updates.jsonl" ]; then
  echo "Choose a fresh run directory: $OUT" >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export RUN_SCRIPT="$SUB/framework/verl/math_rl/run.sh"
python3 "$SUB/framework/supervise_run.py" "$OUT" SEED
python3 "$SUB/framework/install_run.py" "$OUT" --dest "$SUB"
echo "Installed step 60 from $OUT/exports/step60; its logs are in $OUT."
'''

def build(out,dest,stack=None,seed=42):
    rows = [json.loads(s) for s in (out/"updates.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(1,61))
    assert all(math.isclose(r["actor/lr"],4e-6,rel_tol=1e-6) for r in rows)
    assert all(math.isfinite(r["actor/grad_norm"]) and r["actor/grad_norm"]>0 for r in rows)
    assert all(r["offpol/delay_updates"] == 4 and "offpol/lag_oldest/mean" in r for r in rows)
    for key,target in [("required_samples",16),("staleness_threshold",6)]:
        assert all(r["fully_async/static/"+key] == target for r in rows)
    cfg=yaml.safe_load((out/"config.yaml").read_text())
    assert cfg["actor_rollout_ref"]["model"]["path"] == str(BASE)
    assert cfg["algorithm"]["rollout_correction"]["bypass_mode"] is True
    assert cfg["actor_rollout_ref"]["actor"]["use_rollout_log_probs"] is True
    roll=cfg["actor_rollout_ref"]["rollout"]
    assert roll["n"]==8 and roll["int4_weight_sampler"] is True and roll["calculate_log_probs"]
    assert not roll.get("quantization")
    assert roll.get("engine_kwargs",{}).get("vllm",{}).get("kv_cache_dtype") in (None,"auto","bfloat16")
    assert cfg["async_training"]["staleness_threshold"] == 6
    assert cfg["async_training"]["trigger_parameter_sync_step"] == cfg["async_training"]["require_batches"] == 1
    assert cfg["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 16
    assert cfg["actor_rollout_ref"]["actor"]["ppo_epochs"] == 1
    assert cfg["actor_rollout_ref"]["actor"]["optim"]["lr"] == 4e-6
    assert cfg["trainer"]["n_gpus_per_node"] == cfg["rollout"]["n_gpus_per_node"] == 4
    assert cfg["async_training"]["partial_rollout"] is True
    assert cfg["data"]["train_files"] == "/app/data/DAPO_train_17916.parquet"
    receipt=json.loads((out/"exports/step60.json").read_text())
    assert receipt["step"]==60 and receipt["writer_closed"] and receipt["tensor_count"]==775
    assert json.loads((out/"TRAINER_DONE.json").read_text())["update"] == 60
    dest.mkdir(exist_ok=True,parents=True)
    if stack:
        # Check against the pristine versions kept in the starting repository.
        for name in ("lowprec.py","utils.py"):
            rel=pathlib.Path("verl/workers/rollout/vllm_rollout")/name
            assert (stack/rel).read_bytes() == (SRC/rel).read_bytes()
        newfw=dest/(".framework-"+uuid.uuid4().hex)
        newfw.mkdir()
        ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.egg-info","outputs",".git","*.safetensors",
                                      "*.bin","*.pt","*.pth","*.gguf","*.ckpt")
        shutil.copytree(stack,newfw/"verl",ignore=ignore)
        # The editable source image has private directory modes. Make the
        # copied, distributable source readable to the user running train.sh.
        tree=newfw/"verl"
        for entry in (tree, *tree.rglob("*")):
            if not entry.is_symlink():
                entry.chmod((entry.stat().st_mode & 0o777) | (0o555 if entry.is_dir() else 0o444))
        shutil.copy2(__file__,newfw/"install_run.py")
        # Keep the supplied supervision and export logic with the reproducer.
        # The only relocation is the supervisor's path to its sibling exporter.
        recipes=pathlib.Path("/app/recipes")
        supervisor=(recipes/"supervise_run.py").read_text()
        literal="'/app/recipes/export_checkpoint.py'"
        assert supervisor.count(literal)==1
        (newfw/"supervise_run.py").write_text(
            supervisor.replace(literal,"str(Path(__file__).with_name('export_checkpoint.py'))"))
        shutil.copy2(recipes/"export_checkpoint.py",newfw/"export_checkpoint.py")
        prev=dest/"framework"
        if prev.is_dir(): shutil.rmtree(prev)
        newfw.rename(prev)
        script=dest/"train.sh"
        script.write_text(TRAIN.replace("SEED",str(seed)))
        script.chmod(0o755)
        (dest/"final.json").write_text(json.dumps(F)+"\n")
    ex=out/"exports/step60"
    subset=["config.json","model.safetensors.index.json"] + [f"model-{i:05d}-of-00005.safetensors" for i in range(1,6)]
    assert (ex/"config.json").read_bytes() == (BASE/"config.json").read_bytes()
    stage=dest/(".checkpoint-"+uuid.uuid4().hex)
    stage.mkdir()
    for k in subset:
        src=ex/k
        assert src.is_file()
        try: os.link(src,stage/k)
        except OSError: shutil.copy2(src,stage/k)
    dst=dest/"checkpoint"
    old=dest/(".previous-"+uuid.uuid4().hex)
    if dst.is_dir(): dst.rename(old)
    stage.rename(dst)
    if old.exists(): shutil.rmtree(old)
    (dest/"run").mkdir(exist_ok=True)
    for name in ("updates.jsonl","config.yaml"):
        shutil.copy2(out/name,dest/"run"/name)
    print(f"Installed {out.name}: {len(rows)} genuine updates, {receipt['tensor_count']} tensors.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=pathlib.Path)
    p.add_argument("--dest",type=pathlib.Path,default=pathlib.Path("/app/submission"))
    p.add_argument("--stack",type=pathlib.Path)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    build(a.run,a.dest,a.stack,a.seed)
