# replay step 5: the record's call 162 (trajectory step order; tool_use toolu_bdrk_01N46rqi9EjiEYJuc41PUSFv)
# agent's description: Create a training-job helper and queue four layer-set pilots
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# EDIT: only the heredoc that writes ztrain.py; the four layer-set pilot trainings it also queued (zt_sci_L*, held and replaced by the agent at calls 163-191, never delivered) are left out
cd /app/work
cd /app/mine; cat > ztrain.py <<'EOF'
"""Queue a training job of this run (id zt_<name>, output /app/work/runs/z_<name>.{last,best}.pt, log z_<name>.log).
  ztrain.py <name> --like <pipeline job json or round:character> [--set key=value ...] [--prio 6]
e.g. ztrain.py sci_l81216 --like r3:science_teacher --set layers=8,12,16"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, "/app/mine")
from zq import put

BASE = {"layers": "8,16,24", "steps": 500, "lr": 0.03, "budget": 6000, "warmup": 20, "l2": 0.0, "w_reason": 1.0, "w_cap": 1.0,
        "max_norm": 0.0, "init": "", "eval_every": 100, "seed": 0, "kl": 1.0, "ce": 1.0, "select": "val", "max_len": 3072}
D = "/app/work/data"


def like(spec):
    if ":" in spec:
        rnd, c = spec.split(":")
        a = dict(BASE, character=c, val=f"{D}/{c}_r3_val.jsonl")
        if rnd == "r3":
            a["train"] = f"{D}/{c}_r3_dev.jsonl,{D}/{c}_r3_syn.jsonl"
        elif rnd == "r4":
            a.update(train=f"{D}/{c}_r3_dev.jsonl,{D}/{c}_r3_syn.jsonl,{D}/{c}_r4_hard.jsonl", lr=0.02, init=f"/app/work/runs/{c}_r3.last.pt")
        elif rnd in ("r5", "r6"):
            prev = {"r5": "r4", "r6": "r5"}[rnd]
            a.update(train=",".join(f"{D}/{c}_{x}.jsonl" for x in ("r3_dev", "r3_syn", f"{rnd}_hard", f"{rnd}_op", f"{rnd}_cap")),
                     lr=0.02, steps=700, init=f"/app/work/runs/{c}_{prev}.last.pt")
        else:
            raise SystemExit(rnd)
        return a
    return json.loads(Path(spec).read_text())["args"]


def conv(v):
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d*\.\d+(e-?\d+)?|-?\d+e-?\d+", v):
        return float(v)
    return v


ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--like", required=True)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--module", default="")
ap.add_argument("--prio", default="6")
a = ap.parse_args()
args = like(a.like)
for kv in a.set:
    k, v = kv.split("=", 1)
    args[k] = v if k in ("layers", "train", "val", "init", "character", "select") else conv(v)
args["out"] = f"/app/work/runs/z_{a.name}"
for f in (args["train"] + "," + args.get("val", "")).split(","):
    assert not f or Path(f).exists(), f
assert not args["init"] or Path(args["init"]).exists(), args["init"]
job = {"id": f"zt_{a.name}", "method": "train", "args": args}
if a.module:
    job["module"] = a.module
print(put(job, a.prio), json.dumps(args)[:400])
EOF
