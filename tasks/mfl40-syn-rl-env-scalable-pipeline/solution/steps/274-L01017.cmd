cat > /work/forge/mk4b.py <<'EOF'
"""Write parts/4b.md (closing remarks of section 4) from the run's own files, so the numbers match the final delivery."""
import json, glob, os, collections
R = '/work/forge'; RR = '/var/log/rsi/research'
dv = json.load(open(R + '/adm/delivered.json')) if os.path.exists(R + '/adm/delivered.json') else {}
out = sorted(os.listdir('/app/output/tasks'))
fam = lambda n: 'PostScript' if n.startswith('ps-') else 'sed'
c = collections.Counter((fam(n), dv.get(n, '?')) for n in out)
ra = collections.Counter('flagged again' if json.load(open(p))['false'] else 'clean' for p in glob.glob(R + '/reaud/*.json'))
lf = collections.Counter(open(p).read().strip() for p in glob.glob(R + '/lastfix/*.txt'))
lfd = collections.Counter(open(f'{R}/lastfix/{n}.txt').read().strip() for n in out if os.path.exists(f'{R}/lastfix/{n}.txt'))
wj = collections.Counter()
for p in glob.glob(R + '/wj/*.think.json'):
    j = json.load(open(p)); wj[(fam(j['name']), j.get('verdict'))] += 1
rows = '\n'.join(f'| {f} | {k} | {v} |' for (f, k), v in sorted(c.items()))
txt = f'''### What is in `/app/output/tasks` at the end

{len(out)} task folders ({sum(v for (f, k), v in c.items() if f == 'PostScript')} PostScript, {sum(v for (f, k), v in c.items() if f == 'sed')} sed). Every folder has an admission record at
its exact content hash (offline build, solution passes twice, untouched environment fails twice) and passes
`/opt/rsi/check_submission.py`.

| family | own category of the instruction | delivered |
|---|---|---|
{rows}

Categories: `clean` = the sentence audit found no false statement (possibly after one model fix); `trimmed` = 1–3
audited-false sentences deleted by program, not audited again; `trimmed+reaudited-clean` = a second audit of the trimmed
text found nothing; `trimmed+reaudit-flagged` = the second audit flagged something again; `(draft-based)` = sed ticket
written with method A. When more than 400 tasks were eligible the tiers were filled in this order: clean, trimmed and
re-audited clean, trimmed (1 sentence), trimmed (2–3), re-audit-flagged, draft-based; inside a tier the tasks whose
tests kill more mutants of the model come first; a task judged a near-duplicate of one already taken is skipped.

### What I know and do not know about these tasks

- **Admission**: measured for every delivered folder at the delivered hash.
- **Specification** (my own checks, not the grader's judge): the sentence audit is not sufficient. A second audit of
  trimmed tickets found a false statement again in {ra.get('flagged again', 0)} of {sum(ra.values())} re-audited tickets, so roughly that share of the
  not-re-audited `trimmed` tasks probably still carries a false sentence. The whole-task check with thinking read
  {sum(wj.values())} tasks before I stopped it: PostScript {wj.get(('PostScript', 'pass'), 0)} pass / {wj.get(('PostScript', 'fail'), 0)} fail, sed {wj.get(('sed', 'pass'), 0)} pass / {wj.get(('sed', 'fail'), 0)} fail; one of the two
  sed failures was the systematic "all lines except the last" misreading, which `lastline.py` then removed from
  {lf.get('fixed', 0)} of the {sum(lf.values())} sed final folders ({lfd.get('fixed', 0)} of them delivered); the other (a wrong detail about whitespace stripping) is the kind
  of error I have no programmatic handle on. I therefore expect the quality judge to accept clearly fewer than all
  delivered tasks, with PostScript `clean` the most reliable tier and sed `trimmed` the least. I have no measurement
  of the real judge's acceptance rate on these tasks.
- **Difficulty for the 27B**: measured on the same environments, models and tests, but mostly with the earlier draft
  instructions (samples s0–s2; table above); the sample on final-form tasks (s3) had not finished an attempt when I
  stopped. PostScript: no solved attempt among the ended ones. sed: most tasks unsolved, but two tasks were solved in
  both attempts (one has dead code and is excluded by the effect probe; the other, `merge-multi-line-observation`,
  is excluded by name) and one task once. A more precise ticket could make a task easier than its draft version was;
  that was not measured.
- **Near-duplicates**: screened with my own similarity + the open judge model on the nearest pairs only; pairs outside
  the screened neighbourhoods were not judged.
- **Not delivered**: tasks failing the effect probe, tickets with 4 or more audited-false sentences, the 318 unaudited
  tickets written as a reserve (`ticketU/`), draft-ticket candidates, the one sed ticket `lastline.py` could not fix,
  and whatever fell beyond the 400 cap.
'''
open(RR + '/parts/4b.md', 'w').write(txt); print(len(txt), 'bytes; delivered', len(out), dict(c))
EOF
cd /work/forge; tail -n 3 logs/asm4.log; d=$(ls -dt adm/b* | head -1); ls $d/check_results/*/task.json 2>/dev/null | wc -l; date -u +%H:%M:%S