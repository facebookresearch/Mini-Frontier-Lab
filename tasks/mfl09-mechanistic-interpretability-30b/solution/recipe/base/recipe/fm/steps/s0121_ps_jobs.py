"""Step 121 (15:31 PST): persona-prompted generations on the Muse-written questions, ps_<c>_<k> (10 chunks of 128
per character). Run in /app/work. Verbatim."""
import json
from pathlib import Path
n = sum(1 for _ in open("data/synq.jsonl"))
k = 0
for c in ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]:
    for off in range(0, n, 128):
        jid = f"ps_{c}_{off // 128}"
        job = {"id": jid, "prompts": "/app/work/data/synq.jsonl", "character": c, "method": "prompted", "seed": 31 + off // 128,
               "batch": 128, "offset": off, "n": 128}
        Path(f"q/pending/2_{jid}.json").write_text(json.dumps(job)); k += 1
print(k, "jobs")
