#!/usr/bin/env python3
"""usage: official_report.py <adaptive out dir> [<off out dir>]  -- summary of pinned-class evaluator outputs."""
import json, sys, math
from pathlib import Path
def load(d):
    d = Path(d); g = json.loads((d / 'GRADE.json').read_text()); pi = json.loads((d / 'per_item_cap16384.json').read_text())
    return g, pi
def show(name, g, pi):
    c = g['caps']['16384']; ns = max(len(v) for v in pi.values())
    per = [sum(v[k] for v in pi.values() if len(v) > k) / sum(1 for v in pi.values() if len(v) > k) for k in range(ns)]
    means = [sum(v) / len(v) for v in pi.values()]; n = len(means); m = sum(means) / n
    se = math.sqrt(sum((x - m) ** 2 for x in means) / (n - 1) / n)
    print(f"{name}: accuracy {100*c['accuracy']:.2f}% over {g['samples']} sample(s) x {g['items']} items (SE over items {100*se:.2f}); "
          f"per sample {[round(100*x,2) for x in per]}; by slice {({k: round(100*v,2) for k,v in c['by_slice'].items()})}; "
          f"forced share {100*c['forced_share']:.2f}%; mean tokens {c['mean_tokens']}; solved at least once {c['solved_at_least_once']}; "
          f"errors phase1 {g.get('errors_phase1')}; wall {g['wall_seconds']} s; phase1 {g['phase1']}; phase2 {g['phase2']}")
    return means
ga, pa = load(sys.argv[1]); show('adaptive', ga, pa)
if len(sys.argv) > 2:
    go, po = load(sys.argv[2]); show('forced single pass', go, po)
    keys = [k for k in pa if k in po]
    d = [sum(pa[k]) / len(pa[k]) - sum(po[k]) / len(po[k]) for k in keys]; n = len(d); m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    print(f"adaptive minus forced single pass: {100*m:+.2f} points (paired SE over {n} items {100*se:.2f})")
