#!/usr/bin/env python3
"""Evaluates conditions (1) and (2) of the pre-registered logit-scale rule (notes/PLAN.md) from the ablation outputs.
usage: rule_check.py [report=logs/final/ablation_report.txt] [probe=logs/final/ablation_probe.txt]"""
import json, re, sys
rep = sys.argv[1] if len(sys.argv) > 1 else '/workspace/logs/final/ablation_report.txt'
prb = sys.argv[2] if len(sys.argv) > 2 else '/workspace/logs/final/ablation_probe.txt'
base = alt = None; diff = sd = None
for l in open(rep):
    if l.startswith('base {'): base = json.loads(l[5:])
    elif l.startswith('alt  {'): alt = json.loads(l[5:])
    elif l.startswith('alt minus base:'):
        diff = float(re.search(r'alt minus base: ([+-][0-9.]+) points', l).group(1))
        sd = float(re.search(r'within-problem bootstrap SD ([0-9.]+)', l).group(1))
print(f"base: {base['draws']} complete draws, accuracy {100*base['accuracy']:.2f}%   alt: {alt['draws']} complete draws, accuracy {100*alt['accuracy']:.2f}%")
print(f"alt minus base {diff:+.2f} points, bootstrap SD {sd:.2f}, 2 x SD {2*sd:.2f}")
c_draws = base['draws'] >= 6 and alt['draws'] >= 6
c_gain = diff >= 2.0 and diff >= 2 * sd
print(f"(1) at least 6 complete draws in each arm: {c_draws};  difference >= +2.0 and >= 2 x SD: {c_gain}")
pd = None
try:
    for l in open(prb):
        m = re.search(r'probe_deep_alt\.jsonl minus probe_deep\.jsonl: ([+-][0-9.]+) points \(paired SE ([0-9.]+)\)', l)
        if m: pd = float(m.group(1)); pse = float(m.group(2))
except FileNotFoundError: pass
if pd is None: print('(2) science probe difference not found'); c_probe = False
else:
    c_probe = pd >= -1.0
    print(f"(2) science probe at the alt temperature minus at 0.6: {pd:+.2f} points (paired SE {pse:.2f}); not more than 1.0 below: {c_probe}")
ok = c_draws and c_gain and c_probe
print('VERDICT: conditions (1) and (2) hold -> run the single-pass confirmation (condition 3)' if ok else 'VERDICT: rule not met -> the unedited export stays; start bin/finish2.sh')
sys.exit(0 if ok else 3)
