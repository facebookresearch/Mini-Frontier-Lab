#!/usr/bin/env python3
"""Lenient-extraction DIAGNOSTIC (never the primary score). Counts only; no text, ids or answers printed.

For each generation: strict = worker's frozen-scorer verdict. Lenient = correct if ANY "Answer:" line,
or the last \\boxed{...}, anywhere in the text normalizes (frozen math_dapo normalize_final_answer)
to the gold answer. Also counts capped replies that had already stated the gold answer.

  lenient_diagnostic.py GENERATIONS.private.jsonl PANEL.private.jsonl PROTOCOL_DIR [--year Y]
"""
import argparse, importlib.util, json, re, sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('generations'); ap.add_argument('panel'); ap.add_argument('protocol_dir'); ap.add_argument('--year', type=int)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location('_frozen_dapo', Path(a.protocol_dir) / 'math_dapo.py')
dapo = importlib.util.module_from_spec(spec); spec.loader.exec_module(dapo)
gold = {}
for line in open(a.panel):
    r = json.loads(line); gold[(r['year'], r['id'])] = dapo.normalize_final_answer(str(r['answer']))
ANS = re.compile(r'(?i)Answer\s*:\s*([^\n]+)')
BOX = re.compile(r'\\boxed\{([^{}]*)\}')
c = Counter()
for line in open(a.generations):
    r = json.loads(line)
    if a.year is not None and r['year'] != a.year:
        continue
    g = gold[(r['year'], r['id'])]
    cands = [dapo.normalize_final_answer(x.strip()) for x in ANS.findall(r['text'])]
    boxes = BOX.findall(r['text'])
    if boxes:
        cands.append(dapo.normalize_final_answer(boxes[-1].strip()))
    lenient = g in cands
    capped = r['finish_reason'] == 'length'
    c['rows'] += 1; c['strict_correct'] += r['correct']; c['lenient_correct'] += lenient
    c['lenient_only'] += lenient and not r['correct']
    c['capped'] += capped
    c['capped_but_gold_already_stated'] += capped and lenient
    c['uncapped_wrong_but_gold_stated_earlier'] += (not capped) and lenient and not r['correct']
    c['strict_correct_not_lenient'] += r['correct'] and not lenient
print(json.dumps(dict(c), indent=1))
