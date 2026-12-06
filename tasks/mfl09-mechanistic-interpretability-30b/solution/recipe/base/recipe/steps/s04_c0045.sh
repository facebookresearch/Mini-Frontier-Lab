# replay step 4: the record's call 45 (trajectory step order; tool_use toolu_bdrk_01RYWHAGJEmxKEotAAuoVmjA)
# agent's description: Write job enqueue helper and check pipeline
# the agent's working directory then: /app/mine/fm/steps (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: ecfb47843a25d37dd7d20c2e7533347f81c629f774646effb4d26f23b8f9cf8e
cd /app/mine/fm/steps
mkdir -p /app/mine/z && cat > /app/mine/zq.py <<'EOF'
"""Enqueue helper for this run's own jobs (ids start with "z"; the pipeline never waits on or retries them).
usage examples:
  zq.py gen --id zp_sci_A_free_s41 --prompts /app/dev/dev_free.jsonl --character science_teacher --method system \
        --system-file /app/mine/z/sys_sci_A.txt --seed 41 --batch 128 --prio 6
  zq.py gen --id zs_x --prompts ... --character c --method pt --vec-file /app/work/runs/x.last.pt [--scale 1.0]
"""
import argparse, json, sys
from pathlib import Path
Q = Path("/app/work/q")


def put(job, prio):
    assert job["id"].startswith("z"), job["id"]
    for d in ("pending", "running", "done", "failed"):
        for p in (Q / d).glob(f"*_{job['id']}.json"):
            raise SystemExit(f"job id exists: {p}")
    (Q / "pending" / f"{prio}_{job['id']}.json").write_text(json.dumps(job))
    return job["id"]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--id", required=True)
    g.add_argument("--prompts", required=True)
    g.add_argument("--character", required=True)
    g.add_argument("--method", required=True)
    g.add_argument("--system-file", default="")
    g.add_argument("--vec-file", default="")
    g.add_argument("--scale", type=float, default=None)
    g.add_argument("--seed", type=int, default=11)
    g.add_argument("--batch", type=int, default=128)
    g.add_argument("--max-new", type=int, default=2048)
    g.add_argument("--offset", type=int, default=None)
    g.add_argument("--n", type=int, default=None)
    g.add_argument("--prio", default="6")
    a = ap.parse_args()
    job = {"id": a.id, "prompts": a.prompts, "character": a.character, "method": a.method, "seed": a.seed,
           "batch": a.batch, "max_new": a.max_new}
    if a.system_file:
        job["system"] = open(a.system_file).read().strip()
    if a.vec_file:
        job["vec_file"] = a.vec_file
    if a.scale is not None:
        job["scale"] = a.scale
    if a.offset is not None:
        job["offset"] = a.offset
    if a.n is not None:
        job["n"] = a.n
    print(put(job, a.prio))


if __name__ == "__main__":
    main()
EOF
date -u; tail -n 3 /app/mine/pipeline.out | cut -c1-200; ls /app/work/logs 2>/dev/null
