"""Synthetic stand-in for the real panels, used only to exercise the search logic of endgame.py on CPU.
Metrics are smooth functions of the per-group mixing weights over the snapshot keys (staleness u in [0,1])."""
import hashlib
import json
import math
import os

import numpy as np

STEPS = [18928, 20748, 22568, 24388, 25844, 27300, 28756, 29848, 30940, 32032, 33124, 34216, 35308]
K = [f'ema_{s}' for s in STEPS] + ['A']
U = np.array([1 - (s - 18928) / (36400 - 18928) for s in STEPS] + [0.0])
GROUPS = ('blocks', 'emb', 'head')
VARIANTS = {
    # shares (blocks, emb, head) per panel; G = spread gain, H = diversity gain, C = staleness cost, p = its exponent
    'v1': {'aS': (0.60, 0.30, 0.10), 'aE': (0.55, 0.10, 0.35), 'GS': 0.022, 'HS': 0.004, 'CS': 0.004, 'pS': 2.0,
           'GE': 0.003, 'HE': 0.001, 'CE': 0.022, 'pE': 1.5, 'v0': 0.05},
    'v2': {'aS': (0.70, 0.20, 0.10), 'aE': (0.70, 0.20, 0.10), 'GS': 0.020, 'HS': 0.006, 'CS': 0.010, 'pS': 2.0,
           'GE': 0.002, 'HE': 0.002, 'CE': 0.016, 'pE': 1.0, 'v0': 0.08},
    'v3': {'aS': (0.50, 0.40, 0.10), 'aE': (0.40, 0.05, 0.55), 'GS': 0.024, 'HS': 0.003, 'CS': 0.002, 'pS': 2.0,
           'GE': 0.004, 'HE': 0.000, 'CE': 0.030, 'pE': 2.0, 'v0': 0.04},
}
for _n, _ce in (('v1', 0.040), ('v2', 0.030), ('v3', 0.055)):      # binding versions: a higher English staleness cost
    VARIANTS['b' + _n[1]] = dict(VARIANTS[_n], CE=_ce)
VARIANTS['c1'] = dict(VARIANTS['v1'], BS=0.010, CS=0.007)
VARIANTS['c2'] = dict(VARIANTS['v2'], BS=0.014, CS=0.012, CE=0.020)
VARIANTS['c3'] = dict(VARIANTS['v3'], BS=0.008, CS=0.005, CE=0.036)
VARIANTS['d1'] = dict(VARIANTS['v1'], aS=(0.65, 0.25, 0.10), aE=(0.65, 0.20, 0.15), BS=0.012, CS=0.007, CE=0.034)
VARIANTS['d2'] = dict(VARIANTS['v2'], BS=0.016, CS=0.012, CE=0.030)
VARIANTS['d3'] = dict(VARIANTS['v3'], aS=(0.55, 0.35, 0.10), aE=(0.60, 0.25, 0.15), BS=0.012, CS=0.006, CE=0.045)
S0, E0, R0 = 0.9332, 0.7602, 0.9375


def vec(w):
    x = np.array([float(w.get(k, 0.0)) for k in K])
    return x / x.sum()


def feats(x):
    m = float((x * U).sum())
    v = float((x * (U - m) ** 2).sum())
    h = float((x ** 2).sum())
    return m, v, h


def metrics(weights, groups, variant='v1', pert=(0.0, 0.0, 0.0)):
    """Returns (D_S, D_E, R) at context 2048, scale 1. pert = relative perturbations of (CE, GE, CS) (subset panels)."""
    P = VARIANTS[variant]
    base = vec(weights)
    xs = {'blocks': base, 'emb': vec(groups['emb']) if groups.get('emb') else base,
          'head': vec(groups['head']) if groups.get('head') else base}
    S, E = S0, E0
    for gi, g in enumerate(GROUPS):
        m, v, h = feats(xs[g])
        gain = 1 - math.exp(-v / P['v0'])
        S += P['aS'][gi] * (-(P['GS'] * gain + P['HS'] * (1 - h)) - P.get('BS', 0.0) * m + P['CS'] * (1 + pert[2]) * m ** P['pS'])
        E += P['aE'][gi] * (-(P['GE'] * (1 + pert[1]) * gain + P['HE'] * (1 - h)) + P['CE'] * (1 + pert[0]) * m ** P['pE'])
    R = R0 + 0.8 * (S - S0) + 0.1 * (E - E0)
    return S, E, R


def jitter(job, salt, sigma):
    h = hashlib.sha1((json.dumps([job['weights'], job.get('groups')], sort_keys=True) + salt).encode()).digest()
    u1 = (int.from_bytes(h[:4], 'big') + 1) / 2 ** 32
    u2 = int.from_bytes(h[4:8], 'big') / 2 ** 32
    return sigma * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


E_OFF = float(os.environ.get('SIM_E_OFFSET', '0.0007'))


def score_job(job, variant, seed, sub_noise):
    """bpb lists per scale for every requested panel (subset panels see a slightly different landscape)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=3) * sub_noise          # fixed per seed: the subset's relative deviation of (CE, GE, CS)
    T = int(job.get('T', 2048))
    dT = {2048: (0.0, 0.0), 3072: (-0.00020, -0.00030), 4096: (-0.00026, -0.00035)}.get(T, (0.0, 0.0))
    out = {}
    for name, (mod, rem) in job['sets'].items():
        sub = int(mod) > 1
        S, E, R = metrics(job['weights'], job.get('groups') or {}, variant, tuple(z) if sub else (0.0, 0.0, 0.0))
        val = {'D_S': S + dT[0] + (0.0011 if sub else 0.0), 'D_E': E + dT[1] - (E_OFF if sub else 0.0), 'R_unseen': R + dT[0]}[name]
        val += jitter(job, name, 1.0e-5)        # stands for the BF16 rounding of each average
        out[name] = [val + 0.012 * (float(s) - 1.004) ** 2 for s in job.get('scales', [1.0])]
    return out
