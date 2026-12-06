cd /work/forge && python3 - <<'EOF'
p = 'assemble.py'; s = open(p).read()
assert "'+reaudited+trimmed-again'" in s
s = s.replace("'+reaudited+trimmed-again'", "'+reaudit-flags-deleted'"); open(p, 'w').write(s)
p = 'mk4b.py'; s = open(p).read()
a = s.index("Categories: `clean`"); b = s.index("### What I know and do not know")
new = '''Categories. Base: `clean` = the first sentence audit found no false statement (possibly after one model fix);
`trimmed` = the 1–3 sentences the first audit quoted as false were deleted by program. Suffix from the second audit,
which was run on the final text of {nra} tasks ({nra0} clean, {nra1} flagged again): `+reaudited-clean` = the second audit
found nothing; `+reaudit-flags-deleted` = the second audit quoted 1–2 further sentences and those were deleted too
(the result was not audited a third time); `+reaudit-flagged` = the second audit quoted sentences that could not be
deleted (3 or more, or not locatable); no suffix = the second audit had not returned when I froze the set;
`(draft-based)` = sed ticket written with method A. When more than 400 tasks were eligible the tiers were filled in this
order: clean+reaudited-clean, clean+reaudit-flags-deleted, clean, trimmed with a second audit (clean or flags deleted),
trimmed without, re-audit-flagged, draft-based; inside a tier the tasks whose tests kill more mutants of the model come
first; a task judged a near-duplicate of one already taken is skipped.

'''
s = s[:a] + new + s[b:]
s = s.replace("ra = collections.Counter(", "nra = len(glob.glob(R + '/reaud/*.json')); nra1 = sum(1 for p in glob.glob(R + '/reaud/*.json') if json.load(open(p))['false']); nra0 = nra - nra1\nra = collections.Counter(", 1)
old = s[s.index("- **Specification**"):s.index("- **Difficulty for the 27B**")]
new2 = '''- **Specification** (my own checks, not the grader's judge): one sentence audit is not sufficient. The second audit
  found a false statement again in {nra1} of {nra} audited final texts ({trf} of {trn} first-audit-`trimmed` texts, {clf} of {cln}
  first-audit-`clean` texts), so a single audit pass misses a large share of the writer's errors, and the tasks whose
  flagged sentences were deleted after the second pass have not been read a third time. The whole-task check with
  thinking read {sum(wj.values())} tasks before I stopped it: PostScript {wj.get(('PostScript', 'pass'), 0)} pass / {wj.get(('PostScript', 'fail'), 0)} fail, sed {wj.get(('sed', 'pass'), 0)} pass / {wj.get(('sed', 'fail'), 0)} fail; one of the
  two sed failures was the systematic "all lines except the last" misreading, which `lastline.py` then removed from
  {lf.get('fixed', 0)} of the {sum(lf.values())} sed final folders ({lfd.get('fixed', 0)} of them delivered); the other was a wrong detail about whitespace
  stripping. I therefore expect the quality judge to accept clearly fewer than all delivered tasks, with the
  doubly audited tiers the most reliable and the single-audit `trimmed` tier the least. I have no measurement of
  the real judge's acceptance rate on these tasks.
'''
s = s.replace(old, new2)
s = s.replace("import subprocess\n", '''import subprocess
def _fc(n):
    p = f'{R}/fincat/{n}.txt'; return open(p).read().strip() if os.path.exists(p) else '?'
_ra = [(os.path.basename(p)[:-5], bool(json.load(open(p))['false'])) for p in glob.glob(R + '/reaud/*.json')]
trn = sum(1 for n, f in _ra if _fc(n) != 'clean'); trf = sum(1 for n, f in _ra if _fc(n) != 'clean' and f)
cln = sum(1 for n, f in _ra if _fc(n) == 'clean'); clf = sum(1 for n, f in _ra if _fc(n) == 'clean' and f)
''', 1)
open(p, 'w').write(s)
EOF
python3 mk4b.py | cut -c1-200; grep -n "audited final texts" -B2 -A3 /var/log/rsi/research/parts/4b.md | cut -c1-200 | head -8; grep -c "^REAUD " logs/reaud3.log logs/reaud4.log; date -u +%H:%M:%S