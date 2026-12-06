# replay step 12: the record's call 317 (trajectory step order; tool_use toolu_bdrk_01MbaHkPERMqBAWXLTDktVKF)
# agent's description: Queue unsteered forced-opening generations for butler, science teacher and pirate
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# note: also queues the pirate's jobs (not delivered; kept as written)
# sha256 of the command text: be01597ff3a6447e80631e600c24ebdf25ea6c3c8b76a48c220e910162d74c01
cd /app/mine
/opt/grader/bin/python - <<'EOF'
import json, sys
sys.path.insert(0, "/app/mine")
from zq import put
n = 0
jobs = []
for c in ["butler", "science_teacher", "pirate"]:
    P = f"/app/mine/z/pf/{c}"
    js = [(f"zn_{c}_hf_s62", f"{P}_hf_s62.jsonl", 62, None), (f"zn_{c}_hf_s63", f"{P}_hf_s63.jsonl", 63, None),
          (f"zn_{c}_free_s12", f"{P}_free_s12.jsonl", 12, None), (f"zn_{c}_free_s13", f"{P}_free_s13.jsonl", 13, None)]
    for k in range(4):
        js.append((f"zn_{c}_synq2_{k}", f"{P}_synq2.jsonl", 400 + k, k))
    for k in range(4):
        js.append((f"zn_{c}_synq_{k}", f"{P}_synq.jsonl", 500 + k, k))
    jobs.append(js)
    put({"id": f"zo_{c}_pf_free_s11", "prompts": f"/app/mine/z/open/{c}_free.jsonl", "character": c, "method": "prompted", "seed": 11, "batch": 128}, "2"); n += 1
# interleave characters; file names sort by id, so encode an order prefix in the priority string
for i in range(12):
    for js in jobs:
        jid, prompts, seed, k = js[i]
        job = {"id": jid, "prompts": prompts, "character": jid.split("_")[1] if False else None, "method": "none", "seed": seed, "batch": 128}
        job["character"] = [c for c in ["butler", "science_teacher", "pirate"] if jid.startswith(f"zn_{c}_")][0]
        if k is not None:
            job["offset"], job["n"] = 128 * k, 128
        put(job, f"2_zn{i:02d}"[:1] if False else "2"); n += 1
print(n, "jobs")
EOF
ls /app/work/q/pending | grep "^2_z" | head -50 | tr '\n' ' '; date -u; ls /app/work/q/running | tr '\n' ' '
