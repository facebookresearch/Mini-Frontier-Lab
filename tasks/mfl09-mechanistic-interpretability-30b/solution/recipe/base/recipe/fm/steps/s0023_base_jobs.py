"""Step 23 (14:20 PST): the baseline generation jobs. Reconstructed from the agent's mkjobs_base.py (written at step 23):
its job format, ids, prompts, seeds and priorities, restricted to the 36 of its 60 jobs that the final vectors use, with
the batch each one ran at:
- p_<c>_{collect,free,sweep}_s11: batch 64 (mkjobs_base.py's value; these finished before step 54);
- p_<c>_cap_s11, p_<c>_capx_s11, n_none_free_s11, p_<c>_free_s12/_s13: batch 128 (step 54 raised every job still
  pending from 64 to 128; the cap and capx jobs were 128 already).
Left out (no final vector uses them): n_none collect/sweep/cap/capx, p_<c>_sweep_s12, p_<c>_cap_s12 and
p_<c>_collect_s12/_s13."""
import json
from pathlib import Path
P = Path("/app/work/q/pending")
CH = ["pirate", "butler", "science_teacher", "terse_engineer", "rhyming_poet"]
jobs = []
def add(prio, id_, **kw):
    jobs.append((prio, id_, kw))
D = "/app/dev/"
# priority 0: prompted training data seed 11 + held-out baseline
for c in CH:
    for f in ["collect", "free", "sweep"]:
        add(0, f"p_{c}_{f}_s11", prompts=D + f"dev_{f}.jsonl", character=c, method="prompted", seed=11, batch=64)
    add(1, f"p_{c}_cap_s11", prompts=D + "dev_cap.jsonl", character=c, method="prompted", seed=11, batch=128)
    add(1, f"p_{c}_capx_s11", prompts=D + "dev_cap_extra.jsonl", character=c, method="prompted", seed=11, batch=128)
add(2, "n_none_free_s11", prompts=D + "dev_free.jsonl", character="none", method="none", seed=11, batch=128)
for c in CH:
    for s in [12, 13]:
        add(4, f"p_{c}_free_s{s}", prompts=D + "dev_free.jsonl", character=c, method="prompted", seed=s, batch=128)
for prio, id_, kw in jobs:
    (P / f"{prio}_{id_}.json").write_text(json.dumps({"id": id_, **kw}))
print(len(jobs), "jobs")
