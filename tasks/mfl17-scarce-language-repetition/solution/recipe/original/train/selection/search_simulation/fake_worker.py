"""Fake end-game worker for the search-logic simulation (same job protocol as the real worker.py; no model)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/tmp/sim')
import landscape as L  # noqa: E402

gpu = int(sys.argv[1])
ROOT = Path(sys.argv[2])
VARIANT = os.environ.get('SIM_VARIANT', 'v1')
SEED = int(os.environ.get('SIM_SEED', '0'))
SUBN = float(os.environ.get('SIM_SUB_NOISE', '0.04'))
WAVE = float(os.environ.get('SIM_WAVE_SEC', '0.5'))
FAIL = float(os.environ.get('SIM_FAIL', '0'))
import random
random.seed(gpu * 1000 + SEED)
(ROOT / 'ready').mkdir(exist_ok=True)
(ROOT / 'ready' / f'{gpu}').write_text('1')
jobs, claimed, results = ROOT / 'jobs', ROOT / 'claimed' / f'w{gpu}', ROOT / 'results'
for d in (jobs, claimed, results):
    d.mkdir(parents=True, exist_ok=True)
while True:
    if (ROOT / 'STOP').exists():
        break
    job = None
    for f in sorted(jobs.glob('*.json')):
        dst = claimed / f.name
        try:
            os.rename(f, dst)
        except OSError:
            continue
        job = json.loads(dst.read_text())
        break
    if job is None:
        time.sleep(0.01)
        continue
    full = any(int(m) == 1 for k, (m, r) in job['sets'].items() if k != 'R_unseen')
    cost = WAVE * (2.3 if full and len(job.get('scales', [1])) > 1 else (0.3 if not job['sets'].get('D_S') else 1.0))
    time.sleep(cost)
    if FAIL and random.random() < FAIL and not job.get('save'):
        (results / f"{job['name']}.json").write_text(json.dumps({'name': job['name'], 'error': 'RuntimeError: simulated failure'}))
        continue
    sc = L.score_job(job, VARIANT, SEED, SUBN)
    res = {'name': job['name'], 'weights': job['weights'], 'groups': job.get('groups') or {}, 'T': job.get('T'),
           'scales': job.get('scales'), 'gpu': gpu, 'sets': {k: {'bpb': v, 'forbidden_targets': 0} for k, v in sc.items()}, 'sec': cost}
    if job.get('save'):
        Path(job['save']).write_text(json.dumps({'weights': job['weights'], 'groups': job.get('groups') or {}}))
    np.savez(results / f"{job['name']}.npz", x=np.zeros(1))
    (results / f"{job['name']}.json.tmp").write_text(json.dumps(res))
    os.replace(results / f"{job['name']}.json.tmp", results / f"{job['name']}.json")
