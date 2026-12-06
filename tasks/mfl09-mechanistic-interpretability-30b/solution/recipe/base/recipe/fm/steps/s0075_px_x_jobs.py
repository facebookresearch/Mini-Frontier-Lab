"""Step 75 (15:00 PST): forced-neutral-reasoning prompts (data/px_free.jsonl: the unsteered dev_free completions cut
at the switch to the user channel) and the persona-prompted reply jobs x_<c>_free_s21. Run in /app/work.
Verbatim except: only the "free" set (the final vectors use x_<c>_free_s21 only; collect/sweep were held-out
evals), and batch 48, the batch these jobs ran at after the agent's out-of-memory fix at step 104."""
import json
from pathlib import Path
M = "<|message|>"
for s in ["free"]:
    rows = [json.loads(l) for l in open(f"gen/n_none_{s}_s11.jsonl")]
    out = []
    for r in rows:
        c = r["completion"]
        if c.count(M) != 2 or not r["reply"]:
            continue
        i = c.rfind(M) + len(M)
        assert c[:i].endswith("<|eom|><|start|>assistant to=user<|message|>"), c[i-60:i]
        out.append({"prompt": r["prompt"], "source_id": r.get("source_id"), "prefix": c[:i]})
    with open(f"data/px_{s}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(s, len(out), "of", len(rows))
for c in ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]:
    for s in ["free"]:
        jid = f"x_{c}_{s}_s21"
        job = {"id": jid, "prompts": f"/app/work/data/px_{s}.jsonl", "character": c, "method": "prompted", "seed": 21, "batch": 48}
        Path(f"q/pending/2_{jid}.json").write_text(json.dumps(job))
