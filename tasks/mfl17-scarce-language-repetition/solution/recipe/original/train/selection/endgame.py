#!/usr/bin/env python3
"""End-game master: picks, on validation panels only, a convex combination of the main run's weight snapshots
(the EMA snapshots saved through the cooldown and the final EMA) and publishes it as the delivered checkpoint.

Nothing is trained here and nothing is fitted by gradient to any text: the script compares a discrete list of fixed
weight averages by bits per byte on D_S (objective), with guards on D_E (English) and on R documents the stream
never trained on (R_unseen); then it compares a few fixed scoring context lengths and a small grid of fixed logit
scales for the chosen average. All rules (RULES) were written before the run ended.

Rounds:
  R1  landscape: the final EMA, uniform tails of the snapshot sequence, sparse / tilted / anchored variants
  R2  per-group alternatives (blocks / input tables / output head) around the R1 choice
  R3  regional descent on each group's weights while time remains (single regional moves, plus composite steps
      proposed by a separable model fitted to each wave of single moves; every step is accepted only on its own score)
  R4  confirmation of the leading candidates on the full panels (+ context lengths and logit scales)
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RULES = {
    'objective': 'D_S bits per byte (search rounds: a fixed subset of documents; confirmation: all documents)',
    'english_tolerance': 0.005,        # D_E may be at most this much above the best D_E of any candidate
    'english_absolute_cap': 0.7700,    # and never above this on the full D_E
    'english_band': 0.0004,            # search rounds compare candidates by D_S + penalty * (D_E - (cap - band))^2 inside the
    'english_band_penalty': 5000.0,    #   last `band` below the cap (0 elsewhere): the search settles just inside the cap
    'english_headroom_finalists': [0.0005, 0.0010],   # R4 also confirms the best candidates this far inside the search cap
    'r_unseen_tolerance': 0.005,       # R_unseen may be at most this much above the final EMA's
    'accept_margin': 0.00003,          # R2/R3: a move must improve the subset D_S by more than this
    'context_margin': 0.0001,          # a context other than the training context must improve full D_S by more
    'context_english_tolerance': 0.0005,
    'scale_margin': 0.0002,            # a logit scale other than 1 must improve full D_S by more than this
    'legality_table': 'every score includes the fixed tokenizer-legality table of the delivered model.py (legality.py)',
}

if os.environ.get('EG_TEST_ENGLISH_CAP'):      # dry runs on fixtures only (a random tiny model cannot meet the real cap)
    RULES['english_absolute_cap'] = float(os.environ['EG_TEST_ENGLISH_CAP'])


WORKER_TPB = 16384      # worker.py's default tokens per batch (TOKENS_PER_BATCH)


def log(msg):
    print(time.strftime('%H:%M:%S', time.gmtime()), msg, flush=True)


def norm(w):
    tot = float(sum(w.values()))
    return {k: float(v) / tot for k, v in w.items() if v / tot > 1e-6}


def uniform(keys):
    return norm({k: 1.0 for k in keys})


def canon(w):
    return sorted((k, round(v, 5)) for k, v in norm(w).items())


def ckey(weights, groups):
    return json.dumps([canon(weights), {g: canon(w) for g, w in sorted((groups or {}).items())}])


class Pool:
    def __init__(self, root, workers, device, sub, cfg, panels, bank_dir, preload):
        self.root = Path(root)
        for d in ('jobs', 'results', 'logs', 'ready', 'claimed'):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        for f in (self.root / 'jobs').glob('*'):
            f.unlink()
        (self.root / 'config.json').write_text(json.dumps(cfg))
        (self.root / 'panels.json').write_text(json.dumps(panels))
        (self.root / 'bank.json').write_text(json.dumps({'dir': str(bank_dir), 'preload': preload}))
        if (self.root / 'STOP').exists():
            (self.root / 'STOP').unlink()
        for f in (self.root / 'ready').glob('*'):
            f.unlink()
        self.procs = {}
        here = Path(__file__).resolve().parent
        for g in workers:
            cmd = [sys.executable, str(here / 'worker.py'), str(g), str(self.root), '--device', device, '--sub', str(sub)]
            self.procs[g] = subprocess.Popen(cmd, stdout=open(self.root / 'logs' / f'worker{g}.log', 'a'),
                                             stderr=subprocess.STDOUT)
        self.wave_sec = None
        self.n = 0
        self.tpb = None      # tokens per batch sent with every job; None = the worker's default (set only after an
                             # out-of-memory failure, see run())

    def alive(self):
        return [g for g, p in self.procs.items() if p.poll() is None]

    def wait_ready(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            ready = {int(f.name) for f in (self.root / 'ready').glob('*')}
            alive = set(self.alive())
            if alive and alive <= ready:
                log(f'workers ready: {sorted(alive)} in {time.time() - t0:.0f}s')
                return sorted(alive)
            if not alive:
                raise RuntimeError('no worker alive')
            time.sleep(0.5)
        ready = {int(f.name) for f in (self.root / 'ready').glob('*')}
        log(f'wait_ready timeout; ready {sorted(ready)}')
        return sorted(ready)

    def run(self, cands, sets, T=2048, scales=(1.0,), timeout=900, _retry=True):
        """Evaluate candidates (label, weights, groups; optional per-candidate sets, T, scales, tpb, save).
        Returns the results in order (None on failure)."""
        names = []
        t0 = time.time()
        fresh = 0
        for c in cands:
            job = {'weights': norm(c['weights']), 'groups': {g: norm(w) for g, w in (c.get('groups') or {}).items()},
                   'sets': c.get('sets', sets), 'T': int(c.get('T', T)), 'scales': [float(s) for s in c.get('scales', scales)]}
            if c.get('tpb') or self.tpb:
                job['tpb'] = int(c.get('tpb') or self.tpb)
            if c.get('save'):
                job['save'] = c['save']
            nm = 'c' + hashlib.sha1(json.dumps(job, sort_keys=True).encode()).hexdigest()[:14]
            job['name'] = nm
            names.append(nm)
            if (self.root / 'results' / f'{nm}.json').exists() and not c.get('save'):
                continue
            self.n += 1
            tmp = self.root / 'jobs' / f'{self.n:05d}_{nm}.tmp'
            tmp.write_text(json.dumps(job))
            tmp.rename(self.root / 'jobs' / f'{self.n:05d}_{nm}.json')
            fresh += 1
        while True:
            missing = [nm for nm in names if not (self.root / 'results' / f'{nm}.json').exists()]
            if not missing:
                break
            if not self.alive():
                log('all workers dead')
                break
            for g, p in self.procs.items():      # re-queue the jobs a dead worker had claimed
                if p.poll() is not None:
                    for f in (self.root / 'claimed' / f'w{g}').glob('*.json'):
                        nm = f.stem.split('_', 1)[1]
                        if not (self.root / 'results' / f'{nm}.json').exists():
                            log(f'worker {g} died; re-queueing {f.name}')
                            f.rename(self.root / 'jobs' / f.name)
            if time.time() - t0 > timeout:
                log(f'timeout with {len(missing)} results missing')
                for f in (self.root / 'jobs').glob('*.json'):   # do not leave stale jobs for later waves
                    try:
                        f.unlink()
                    except OSError:
                        pass
                break
            time.sleep(0.1)
        out, oom, failed = [], [], []
        for c, nm in zip(cands, names):
            f = self.root / 'results' / f'{nm}.json'
            r = json.loads(f.read_text()) if f.exists() else {'error': 'missing'}
            if 'error' in r:
                log(f"candidate {c.get('label')} failed: {r['error'][:300]}")
                if 'out of memory' in r['error'].lower():
                    oom.append(len(out))
                elif r['error'] != 'missing':
                    failed.append(len(out))
                out.append(None)
                continue
            r['label'] = c.get('label')
            r['file'] = nm
            out.append(r)
        if fresh:
            el = time.time() - t0
            waves = math.ceil(fresh / max(1, len(self.alive())))
            self.wave_sec = el / waves
            log(f'evaluated {fresh} candidates in {el:.0f}s ({self.wave_sec:.1f}s per wave)')
        # A job that ran out of GPU memory is repeated with half the tokens per batch (the same documents and windows
        # in smaller batches: the same scores). The smaller batch is kept for the rest of the run.
        cur = min([int(cands[i].get('tpb') or self.tpb or WORKER_TPB) for i in oom], default=0)
        if oom and cur // 2 >= 2048 and self.alive():
            self.tpb = min(self.tpb or WORKER_TPB, cur // 2)
            log(f'{len(oom)} candidates ran out of GPU memory at {cur} tokens per batch: repeating them with {self.tpb}')
            redo = self.run([{k: v for k, v in cands[i].items() if k != 'tpb'} for i in oom], sets, T, scales, timeout)
            for i, r in zip(oom, redo):
                out[i] = r
        # Any other failure is repeated once (its stored failure would otherwise be returned again for the same job).
        if failed and _retry and self.alive():
            log(f'{len(failed)} candidates failed: repeating them once')
            for i in failed:
                for ext in ('.json', '.npz'):
                    try:
                        (self.root / 'results' / f'{names[i]}{ext}').unlink()
                    except OSError:
                        pass
            redo = self.run([cands[i] for i in failed], sets, T, scales, timeout, _retry=False)
            for i, r in zip(failed, redo):
                out[i] = r
        return out

    def stop(self):
        (self.root / 'STOP').write_text('stop')
        t0 = time.time()
        while self.alive() and time.time() - t0 < 20:
            time.sleep(0.5)
        for g, p in self.procs.items():
            if p.poll() is None:
                p.kill()


def bpb(r, name, si=0):
    return r['sets'][name]['bpb'][si]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/app/runs/selection/work')
    ap.add_argument('--bank', default='/app/runs/bank')
    ap.add_argument('--sub', default='/app/submission')
    ap.add_argument('--config', default='/app/runs/main/config.json')
    ap.add_argument('--panels', default='D_S=/data/pools/final/dev/D_S,D_E=/data/pools/final/dev/D_E,R_unseen=/app/runs/selection/R_unseen')
    ap.add_argument('--workers', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ds-mod', type=int, default=2, help='search rounds score every ds-mod-th document of D_S')
    ap.add_argument('--de-mod', type=int, default=4, help='search rounds score every de-mod-th document of D_E')
    ap.add_argument('--stop-search', default='', help='UTC HH:MM[:SS]: no new search wave is started that would end after this')
    ap.add_argument('--search-sec', type=float, default=0, help='alternative to --stop-search: seconds from start')
    ap.add_argument('--publish', default='', help='directory to publish into (checkpoint/model.pt, inference.json); empty = none')
    ap.add_argument('--T', type=int, default=2048)
    ap.add_argument('--T-alt', default='3072,4096')
    ap.add_argument('--scales', default='0.94,0.96,0.98,1.0,1.02,1.04,1.06')
    ap.add_argument('--skip-r3', action='store_true')
    ap.add_argument('--host-freq', default='/app/runs/selection/D_S_host_frequency.npy')
    a = ap.parse_args()

    t_start = time.time()
    if a.stop_search:
        hms = [int(x) for x in a.stop_search.split(':')] + [0]
        now = time.gmtime(t_start)
        day0 = t_start - (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec)
        t_stop = day0 + hms[0] * 3600 + hms[1] * 60 + hms[2]
        if t_stop < t_start - 43200:
            t_stop += 86400
    else:
        t_stop = t_start + (a.search_sec or 600)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    bank = Path(a.bank)
    cfg = json.load(open(a.config))
    panels = dict(x.split('=') for x in a.panels.split(','))
    snaps = sorted((f.stem for f in bank.glob('ema_*.pt')), key=lambda s: int(s.split('_')[1]))
    assert (bank / 'A.pt').exists(), 'bank/A.pt (final EMA) missing'
    K = snaps + ['A']
    n = len(K)
    log(f'keys {K}; search stops at {time.strftime("%H:%M:%S", time.gmtime(t_stop))} UTC')
    pool = Pool(root, [int(x) for x in a.workers.split(',')], a.device, a.sub, cfg, panels, bank, K)
    pool.wait_ready()
    hist = []
    hist_f = open(root / 'history.jsonl', 'a')
    sub_sets = {'D_S': [a.ds_mod, 0], 'D_E': [a.de_mod, 0], 'R_unseen': [1, 0]}
    full_sets = {'D_S': [1, 0], 'D_E': [1, 0], 'R_unseen': [1, 0]}
    pub = Path(a.publish) if a.publish else None
    stage_dir = root / 'publish'
    stage_dir.mkdir(exist_ok=True)

    def record(cands, res, rnd):
        out = []
        for c, r in zip(cands, res):
            if r is None or c.get('save'):
                continue
            rec = {'round': rnd, 'label': c['label'], 'weights': norm(c['weights']),
                   'groups': {g: norm(w) for g, w in (c.get('groups') or {}).items()},
                   'D_S': bpb(r, 'D_S'), 'D_E': bpb(r, 'D_E'), 'R': bpb(r, 'R_unseen'), 'file': r['file']}
            hist.append(rec)
            hist_f.write(json.dumps(rec) + '\n')
            hist_f.flush()
            out.append(rec)
        return out

    def evaluate(cands, rnd, timeout=None):
        if timeout is None:
            timeout = max(240, 6 * (pool.wave_sec or 60) * math.ceil(len(cands) / max(1, len(pool.alive()))))
        return record(cands, pool.run(cands, sub_sets, a.T, timeout=timeout), rnd)

    def save_job(rec, tag):
        return {'label': f'publish_{tag}', 'weights': rec['weights'], 'groups': rec['groups'],
                'save': str(stage_dir / f'{tag}.ckpt'), 'sets': {'R_unseen': [1, 0]}, 'T': a.T, 'scales': [1.0]}

    def publish(rec, res, tag, expect_r, T, scale, extra=None):
        """Move a worker-written average into the submission (after re-checking its R_unseen score)."""
        src = stage_dir / f'{tag}.ckpt'
        if pub is None or res is None or not src.exists():
            log(f'publish {tag}: skipped (no file)')
            return False
        d = abs(bpb(res, 'R_unseen') - expect_r)
        log(f'publish {tag}: saved average re-scored on R_unseen {bpb(res, "R_unseen"):.6f} (expected {expect_r:.6f}, diff {d:.1e})')
        if d > 3e-4:
            log(f'publish {tag}: REFUSED (the saved average does not reproduce its score)')
            return False
        (pub / 'checkpoint').mkdir(parents=True, exist_ok=True)
        os.replace(src, pub / 'checkpoint' / 'model.pt')
        (pub / 'checkpoint' / 'config.json').write_text(json.dumps(cfg, indent=1))
        (pub / 'inference.json').write_text(json.dumps({'max_seq_len': int(T), 'logit_scale': float(scale)}) + '\n')
        info = {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'stage': tag, 'label': rec['label'],
                'weights': rec['weights'], 'groups': rec['groups'], 'max_seq_len': int(T), 'logit_scale': float(scale)}
        info.update(extra or {})
        (root / 'PUBLISHED.json').write_text(json.dumps(info, indent=1))
        log(f"publish {tag}: {rec['label']} is now the delivered checkpoint (T {T}, scale {scale})")
        return True

    caps = {}

    def feasible(rec):
        return rec['D_E'] <= caps['E'] + 1e-12 and rec['R'] <= caps['R'] + 1e-12

    def merit(rec):
        """What the search rounds minimise: D_S, plus a smooth charge inside the last stretch below the English cap."""
        over = rec['D_E'] - (caps['E'] - RULES['english_band'])
        return rec['D_S'] + (RULES['english_band_penalty'] * over * over if over > 0 else 0.0)

    def best_feasible(recs):
        f = [r for r in recs if feasible(r)]
        return min(f, key=merit) if f else None

    def show(recs, title):
        log(f'--- {title} ---')
        for r in sorted(recs, key=lambda r: r['D_S']):
            log(f"  {r['label']:<36} D_S {r['D_S']:.5f}  D_E {r['D_E']:.5f}  R {r['R']:.5f}  {'ok' if not caps or feasible(r) else 'x'}")

    def wave_fits(k=8):
        est = (pool.wave_sec or 40) * math.ceil(k / max(1, len(pool.alive()))) + 2
        return time.time() + est < t_stop

    # ---------------- R1: landscape ----------------
    mid = (n - 1) / 2
    c1 = [{'label': 'single_A', 'weights': {'A': 1.0}}]
    c1 += [{'label': f'tail_{K[i]}', 'weights': uniform(K[i:])} for i in range(n - 1)]
    extra = []
    for i in (0, 2):
        if i < n - 3:
            extra.append({'label': f'sparse_{K[i]}', 'weights': uniform(K[i:-1:2] + ['A'])})
    for lam in (-0.15, 0.15):
        extra.append({'label': f'tilt_{lam:+.2f}', 'weights': norm({k: math.exp(lam * (i - mid)) for i, k in enumerate(K)})})
    for i in (0, 3):
        if i < n - 2:
            w = {k: 1.0 for k in K[i:]}
            w['A'] = 3.0
            extra.append({'label': f'anchor_{K[i]}', 'weights': norm(w)})
    if n >= 8:
        extra.append({'label': 'two_ends', 'weights': uniform(K[:3] + K[-3:])})
    for i in (n // 3, 2 * n // 3):
        if K[i] != 'A':
            extra.append({'label': f'single_{K[i]}', 'weights': {K[i]: 1.0}})
    c1 += extra
    # one more job: the final EMA on all of D_E. The absolute English cap is a full-panel number, and the level of the
    # search subset differs from the full panel's; this job gives the difference.
    full_ref = {'label': 'single_A_all_of_D_E', 'weights': {'A': 1.0}, 'sets': {'D_E': [1, 0]}}
    res1 = pool.run(c1 + [full_ref], sub_sets, a.T, timeout=600)
    r1 = record(c1, res1[:len(c1)], 'R1')
    ref_A = next((r for r in r1 if r['label'] == 'single_A'), None)
    assert ref_A is not None, 'the final EMA could not be scored'
    caps['E'] = min(r['D_E'] for r in r1) + RULES['english_tolerance']
    caps['R'] = ref_A['R'] + RULES['r_unseen_tolerance']
    if res1[-1] is not None:
        shift = bpb(res1[-1], 'D_E') - ref_A['D_E']
        abs_sub = RULES['english_absolute_cap'] - shift
        log(f"final EMA on all of D_E: {bpb(res1[-1], 'D_E'):.5f}, on the search subset: {ref_A['D_E']:.5f}; the absolute cap "
            f"{RULES['english_absolute_cap']} corresponds to {abs_sub:.5f} on the subset (relative cap {caps['E']:.5f})")
        caps['E_relative'] = caps['E']
        if abs_sub < caps['E']:
            caps['E'] = abs_sub
            log('the absolute English cap is the tighter one: the search rounds use it')
    else:
        log('WARNING: the final EMA could not be scored on all of D_E; the search rounds use the relative English cap only')
    show(r1, f"R1 (caps: D_E <= {caps['E']:.5f}, R <= {caps['R']:.5f})")
    inc = best_feasible(r1) or ref_A
    log(f"R1 choice: {inc['label']}  D_S {inc['D_S']:.5f} D_E {inc['D_E']:.5f} R {inc['R']:.5f}")
    r1_best = inc

    # ---------------- R2: per-group alternatives (and the interim publish of the R1 choice) ----------------
    def P_of(rec):
        g = rec['groups']
        base = rec['weights']
        return {'blocks': g.get('blocks', base), 'emb': g.get('emb', base), 'head': g.get('head', base)}

    def cand_of(P, label):
        gr = {}
        if canon(P['emb']) != canon(P['blocks']):
            gr['emb'] = P['emb']
        if canon(P['head']) != canon(P['blocks']):
            gr['head'] = P['head']
        return {'label': label, 'weights': P['blocks'], 'groups': gr}

    r2_best = None
    try:
        P = P_of(inc)
        alts = {'A': {'A': 1.0}, 'late3': uniform(K[-3:]), 'tailmid': uniform(K[n // 2:]), 'all': uniform(K),
                'early': uniform(K[:n // 2 + 1])}
        c2 = []
        for g in ('blocks', 'emb', 'head'):
            for an, aw in alts.items():
                if canon(aw) == canon(P[g]):
                    continue
                Q = dict(P)
                Q[g] = aw
                c2.append(dict(cand_of(Q, f'{g}={an}'), g=g, alt=aw))
        sj = save_job(inc, 'r1')
        do_r2 = wave_fits(len(c2) + 1)
        jobs2 = ([sj] if pub is not None and inc is not ref_A else []) + (c2 if do_r2 else [])
        r2_best = None
        if jobs2:
            res2 = pool.run(jobs2, sub_sets, a.T, timeout=600)
            if jobs2[0] is sj:
                publish(inc, res2[0], 'r1', inc['R'], a.T, 1.0, {'note': 'interim: R1 choice'})
            r2 = record(jobs2, res2, 'R2')
            if r2:
                show(r2, 'R2 single-group alternatives')
                better = {}
                for rec in r2:
                    g = rec['label'].split('=')[0]
                    if feasible(rec) and merit(rec) < merit(inc) - RULES['accept_margin']:
                        if g not in better or merit(rec) < merit(better[g]):
                            better[g] = rec
                combos = []
                gs = sorted(better)
                if len(gs) >= 2:
                    for comb in [gs] + ([[x, y] for x in gs for y in gs if x < y] if len(gs) == 3 else []):
                        Q = dict(P)
                        for g in comb:
                            Q[g] = alts[better[g]['label'].split('=')[1]]
                        combos.append(cand_of(Q, 'combo:' + '+'.join(better[g]['label'] for g in comb)))
                r2c = evaluate(combos, 'R2c') if combos and wave_fits(len(combos)) else []
                if r2c:
                    show(r2c, 'R2 combinations')
                cand = best_feasible(r2 + r2c)
                if cand is not None and merit(cand) < merit(inc) - RULES['accept_margin']:
                    inc = cand
                r2_best = inc
                log(f"R2 choice: {inc['label']}  D_S {inc['D_S']:.5f} D_E {inc['D_E']:.5f} R {inc['R']:.5f}")
    except Exception as e:  # noqa: BLE001 - the later rounds go on from the choice made so far
        import traceback
        traceback.print_exc()
        log(f"R2 stopped by an error ({type(e).__name__}: {e}); the search goes on from {inc['label']}")

    # ---------------- R3: regional descent (single moves + composite steps) ----------------
    regions = [list(x) for x in np.array_split(np.arange(n), min(4, n))]

    def move(wg, steps, d):
        """Group weights after regional steps {region: t}: t > 0 adds t*d, spread evenly over the region's keys; t < 0
        scales the region's keys down by |t|*d of total weight (at most to zero). Renormalised."""
        w = {k: float(wg.get(k, 0.0)) for k in K}
        for ri, t in steps.items():
            reg = regions[ri]
            if t > 0:
                for i in reg:
                    w[K[i]] += t * d / len(reg)
            elif t < 0:
                mass = sum(w[K[i]] for i in reg)
                f = max(0.0, 1 + t * d / mass) if mass > 0 else 0.0
                for i in reg:
                    w[K[i]] *= f
        return norm(w)

    def composite_steps(probes, base, d, masses):
        """Regional steps (units of d) minimising the search merit under a separable model of one wave of single moves:
        per region a parabola through the scores at -d, 0, +d (a line where only one side was scored)."""
        models = {}
        for ri in range(len(regions)):
            fp, fm = probes.get((ri, 1)), probes.get((ri, -1))
            if fp is None and fm is None:
                continue
            lo = -min(2.0, masses[ri] / d) if fm is not None else 0.0
            hi = 2.0 if fp is not None else 0.0
            coef = {}
            for key in ('D_S', 'D_E', 'R'):
                f0 = base[key]
                if fp is not None and fm is not None:
                    coef[key] = ((fp[key] - fm[key]) / 2, (fp[key] + fm[key] - 2 * f0) / 2)
                elif fp is not None:
                    coef[key] = (fp[key] - f0, 0.0)
                else:
                    coef[key] = (f0 - fm[key], 0.0)
            models[ri] = (lo, hi, coef)

        def score(t):
            p = {key: base[key] + sum(c[key][0] * t[ri] + c[key][1] * t[ri] ** 2 for ri, (lo, hi, c) in models.items())
                 for key in ('D_S', 'D_E', 'R')}
            return merit(p) if feasible(p) else float('inf')

        t = {ri: 0.0 for ri in models}
        best = score(t)
        for _ in range(6):
            for ri, (lo, hi, c) in models.items():
                for x in np.linspace(lo, hi, 33):
                    t2 = dict(t)
                    t2[ri] = float(x)
                    sc = score(t2)
                    if sc < best - 1e-9:
                        best, t = sc, t2
        return {ri: x for ri, x in t.items() if abs(x) > 0.02}, best

    if not a.skip_r3:
        try:
            delta = {'blocks': 0.12, 'emb': 0.12, 'head': 0.12}
            order = ['blocks', 'emb', 'head']
            composites = not os.environ.get('EG_NO_COMPOSITE')      # tests only
            gi = 0
            wave = 0
            pending = []      # composite candidates proposed after the previous wave; scored together with the next one
            while wave_fits(8):
                live = [g for g in order if delta[g] >= 0.03]
                if not live and not pending:
                    break
                P = P_of(inc)
                cs, singles, g, masses = list(pending), {}, None, None
                pending = []
                if live:
                    while order[gi % 3] not in live:
                        gi += 1
                    g = order[gi % 3]
                    gi += 1
                    d_used = delta[g]
                    masses = [sum(P[g].get(K[i], 0.0) for i in reg) for reg in regions]
                    sm = [(ri, sign) for ri in range(len(regions)) for sign in (+1, -1)
                          if not (sign < 0 and masses[ri] < 0.25 * d_used)]
                    minus = sorted((x for x in sm if x[1] < 0), key=lambda x: masses[x[0]])
                    while len(sm) + len(cs) > 8 and minus:       # one job per GPU: the lightest regions lose their "-" move
                        sm.remove(minus.pop(0))
                    for ri, sign in sm:
                        Q = dict(P)
                        Q[g] = move(P[g], {ri: float(sign)}, d_used)
                        c = cand_of(Q, f'r3w{wave}:{g}{"+" if sign > 0 else "-"}{ri}@{d_used:.2f}')
                        singles[c['label']] = (ri, sign)
                        cs.append(c)
                rs = evaluate(cs, f'R3w{wave}')
                base = inc
                srecs = [r for r in rs if r['label'] in singles]
                cand = best_feasible(rs)
                if cand is not None and merit(cand) < merit(inc) - RULES['accept_margin']:
                    log(f"R3 accept {cand['label']}: D_S {inc['D_S']:.5f} -> {cand['D_S']:.5f}  D_E {cand['D_E']:.5f} R {cand['R']:.5f}"
                        f"  (merit {merit(inc):.5f} -> {merit(cand):.5f})")
                    inc = cand
                if g is not None:
                    bs = best_feasible(srecs)
                    if not (bs is not None and merit(bs) < merit(base) - RULES['accept_margin']):
                        delta[g] /= 2
                        log(f'R3 no single move for {g}; delta -> {delta[g]:.3f}')
                    try:
                        Pn = P_of(inc)
                        # the model describes steps from the weights the singles started from: usable if the incumbent's
                        # group is still there, or moved there by one of these very singles
                        usable = composites and (canon(Pn[g]) == canon(P[g]) or inc['label'] in singles)
                        if usable and srecs:
                            steps, pm = composite_steps({singles[r['label']]: r for r in srecs}, base, d_used, masses)
                            single_like = len(steps) == 1 and abs(abs(next(iter(steps.values()))) - 1) < 0.1
                            if steps and not single_like and pm < merit(base) - RULES['accept_margin']:
                                for scale in (1.0, 0.5):
                                    Q = dict(Pn)
                                    Q[g] = move(P[g], {ri: t * scale for ri, t in steps.items()}, d_used)
                                    pending.append(cand_of(Q, f'r3w{wave}:{g}*{scale:.1f}'))
                                log(f"R3 composite for {g}: steps {' '.join(f'{ri}:{t:+.2f}' for ri, t in sorted(steps.items()))}"
                                    f" (x{d_used:.2f}), predicted merit {pm:.5f} vs {merit(base):.5f}")
                    except Exception as e:  # noqa: BLE001 - the composite is an extra; the single moves go on without it
                        log(f'R3 composite skipped: {type(e).__name__}: {e}')
                        pending = []
                wave += 1
        except Exception as e:  # noqa: BLE001 - keep what the search has found and go on to the confirmation
            import traceback
            traceback.print_exc()
            log(f'R3 stopped by an error ({type(e).__name__}: {e}); the incumbent so far is kept')

    r3_best = inc
    log(f"search result: {inc['label']}  D_S {inc['D_S']:.5f} D_E {inc['D_E']:.5f} R {inc['R']:.5f}  ({len(hist)} candidates)")

    # ---------------- R4: confirmation on the full panels, context lengths, logit scales ----------------
    scales = [float(s) for s in a.scales.split(',')]
    i1 = scales.index(1.0)
    T_alt = [int(x) for x in a.T_alt.split(',') if x and int(x) <= 2 * cfg['sequence_len']]
    finalists, seen = [], set()

    n_alive = max(1, len(pool.alive()))
    room = max(3, n_alive - len(T_alt))        # one confirmation job per GPU, the context variants included

    def add(rec, why):
        key = ckey(rec['weights'], rec['groups'])
        if key in seen or len(finalists) >= room:
            return
        seen.add(key)
        finalists.append({'label': rec['label'], 'weights': rec['weights'], 'groups': rec['groups'], 'why': why, 'T': a.T})

    add(r3_best, 'search result')
    add(ref_A, 'final EMA (reference)')
    add(min(r1, key=lambda r: r['D_E']), 'best English of R1 (reference of the cap)')
    for h in RULES['english_headroom_finalists']:      # fallbacks if the search result misses the cap on the full D_E
        roomy = [r for r in hist if feasible(r) and r['D_E'] <= caps['E'] - h]
        if roomy:
            add(min(roomy, key=lambda r: r['D_S']), f'best with English headroom {h}')
    add(r1_best, 'R1 choice')
    if r2_best is not None:
        add(r2_best, 'R2 choice')
    for rec in sorted((r for r in hist if feasible(r)), key=merit):
        if len(finalists) >= room:
            break
        add(rec, 'next best feasible')
    variants = [dict(finalists[0], T=t, why=f'search result at context {t}') for t in T_alt]
    jobs4 = finalists + variants
    res4 = pool.run(jobs4, full_sets, a.T, scales, timeout=900)
    hf = np.load(a.host_freq) if a.host_freq and Path(a.host_freq).exists() else None
    table = []
    for c, r in zip(jobs4, res4):
        if r is None:
            continue
        t = {'label': c['label'], 'why': c['why'], 'T': c['T'], 'weights': c['weights'], 'groups': c['groups'], 'file': r['file'],
             'D_S': r['sets']['D_S']['bpb'], 'D_E': r['sets']['D_E']['bpb'], 'R': r['sets']['R_unseen']['bpb']}
        try:
            z = np.load(root / 'results' / f"{r['file']}.npz")
            if hf is not None and len(z['D_S__docs']) == len(hf):
                import pyarrow.parquet as pq
                nb = pq.read_table(Path(panels['D_S']) / 'docs.parquet', columns=['n_bytes']).column('n_bytes').to_numpy()
                m = hf == 0
                t['D_S_new_hosts'] = float(z['D_S__nll'][i1][m].sum() / math.log(2) / nb[m].sum())
        except Exception as e:  # noqa: BLE001 - diagnostics only
            log(f'new-host slice failed: {e}')
        table.append(t)
    base_rows = [t for t in table if t['T'] == a.T]
    ref = next((t for t in base_rows if t['why'].startswith('final EMA')), None)
    if not base_rows:
        log('R4 produced no result: the checkpoint published so far stays')
        pool.stop()
        return
    if ref is None:
        log('WARNING: the final EMA is missing from R4; its R_unseen score from R1 (same panel, same settings) is used')
    cap_e = min(min(t['D_E'][i1] for t in base_rows) + RULES['english_tolerance'], RULES['english_absolute_cap'])
    cap_r = ref_A['R'] + RULES['r_unseen_tolerance']     # R_unseen is scored in full in every round
    log(f'--- R4 full panels (caps: D_E <= {cap_e:.5f}, R <= {cap_r:.5f}) ---')
    for t in table:
        t['ok'] = bool(t['D_E'][i1] <= cap_e and t['R'][i1] <= cap_r)
        log(f"  {t['label']:<36} T {t['T']}  D_S {t['D_S'][i1]:.5f}  D_E {t['D_E'][i1]:.5f}  R {t['R'][i1]:.5f}"
            f"  new-host {t.get('D_S_new_hosts', float('nan')):.5f}  {'ok' if t['ok'] else 'x '}"
            f"  | D_S by scale {' '.join(f'{v:.5f}' for v in t['D_S'])} | D_E by scale {' '.join(f'{v:.5f}' for v in t['D_E'])}  [{t['why']}]")
    oks = [t for t in base_rows if t['ok']]
    best = min(oks, key=lambda t: t['D_S'][i1]) if oks else ref
    if not oks:
        log('no admissible candidate: keeping the final EMA')
        if ref is None:
            log('... which was not confirmed either: the checkpoint published so far stays')
            pool.stop()
            return
    chosen = best
    # The search result was also scored at other context lengths. Its best admissible context is delivered unless
    # another confirmed average (at the training context) has a lower full D_S than that.
    sr = next((t for t in oks if ckey(t['weights'], t['groups']) == ckey(finalists[0]['weights'], finalists[0]['groups'])), None)
    if sr is not None:
        srb = sr
        for t in sorted((t for t in table if t['T'] != a.T), key=lambda t: t['T']):
            if (t['D_S'][i1] < srb['D_S'][i1] - RULES['context_margin'] and t['D_E'][i1] <= cap_e and t['R'][i1] <= cap_r
                    and t['D_E'][i1] <= sr['D_E'][i1] + RULES['context_english_tolerance']):
                srb = t
        if srb['D_S'][i1] <= best['D_S'][i1]:
            chosen = srb
    si = i1
    for j, s in enumerate(scales):
        if chosen['D_E'][j] <= cap_e and chosen['R'][j] <= cap_r and chosen['D_S'][j] < chosen['D_S'][si]:
            si = j
    if not chosen['D_S'][si] < chosen['D_S'][i1] - RULES['scale_margin']:
        si = i1
    sel = {'selected': chosen['label'], 'why': chosen['why'], 'weights': chosen['weights'], 'groups': chosen['groups'],
           'max_seq_len': chosen['T'], 'logit_scale': scales[si], 'scales': scales, 'rules': RULES,
           'caps_full': {'D_E': cap_e, 'R_unseen': cap_r}, 'caps_search': caps, 'keys': K,
           'search_subsets': sub_sets,
           'metrics_selected': {'D_S': chosen['D_S'][si], 'D_E': chosen['D_E'][si], 'R_unseen': chosen['R'][si]},
           'metrics_selected_scale1': {'D_S': chosen['D_S'][i1], 'D_E': chosen['D_E'][i1], 'R_unseen': chosen['R'][i1]},
           'metrics_final_ema': ({'D_S': ref['D_S'][i1], 'D_E': ref['D_E'][i1], 'R_unseen': ref['R'][i1]} if ref else None),
           'finalists': table, 'search_candidates': len(hist), 'elapsed_sec': round(time.time() - t_start, 1)}
    (root / 'selection.json').write_text(json.dumps(sel, indent=1))
    log(f"SELECTED {chosen['label']} at context {chosen['T']}, logit scale {scales[si]}: {sel['metrics_selected']}")

    # ---------------- publish ----------------
    if pub is not None:
        sj = save_job(chosen, 'final')
        r = pool.run([sj], full_sets, a.T, timeout=300)[0]
        expect = next(t for t in base_rows if ckey(t['weights'], t['groups']) == ckey(chosen['weights'], chosen['groups']))['R'][i1]
        ok = publish(chosen, r, 'final', expect, chosen['T'], scales[si],
                     {'note': 'final selection', 'metrics': sel['metrics_selected']})
        (root / ('FINAL_PUBLISHED' if ok else 'FINAL_PUBLISH_FAILED')).write_text(str(time.time()))
    pool.stop()
    log(f'done in {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main()
