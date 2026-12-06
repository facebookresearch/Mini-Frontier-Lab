python3 - <<'PY'
from pathlib import Path
p=Path('/var/log/rsi/research/PIPELINE.md');p.write_text(p.read_text().replace('sqlvm_pack.py','sqlvm_lane.py').replace('wrapper_replay.py','wrap_audit.py'))
p=Path('recipe_review.tpl');p.write_text(p.read_text().replace('## 1. Recipes reviewed and limitations\nI','## 1. Recipes reviewed and limitations\n\nI'))
PY
cat > verify_bundle.py <<'PY'
"""Cross-check the final portfolio identity across the folder tree, original check reports, manifest and report."""
import hashlib,csv,json,re
from pathlib import Path
from pack import dg
D=Path('/var/log/rsi/research');O=Path('/app/output/tasks')
def load(p):return json.loads(p.read_text())
def check():
 v=load(D/'final-validation.json')
 assert v['folders']==v['format']['folders']==v['format']['format_ok']==400 and v['issues']==[] and v['checks']['reviewed_negative']==0
 assert v['checks']['reviewed_positive']==v['checks']['original_harness_reports']==v['checks']['exact_admission']==v['known_distinct_cores']==400
 with (D/'final-manifest.csv').open() as f:rows=list(csv.DictReader(f))
 with (D/'frozen-specification.tsv').open() as f:rev=list(csv.DictReader(f,delimiter='\t'))
 raw=[j['report'] for j in map(json.loads,(D/'frozen-harness.jsonl').read_text().splitlines())]
 tree={p.name:dg(p) for p in O.iterdir() if p.is_dir()};identity=hashlib.sha256(''.join(n+'\t'+h+'\n' for n,h in sorted(tree.items())).encode()).hexdigest()
 assert len(rows)==len(raw)==len(rev)==400 and tree=={r['task']:r['sha256'] for r in rows}=={r['task']:r['hash'] for r in rev}=={j['task']:j['task_sha256'] for j in raw}
 assert identity==v['portfolio_sha256'] and all(r['admitted']==r['integrated_spec']=='True' for r in rows)
 assert all(x['integrated']=='True' and json.loads(x['individual_receipts']) for x in rev)
 assert all(x['admitted'] is True and x['oracle']==[1,1] and x['nop']==[0,0] and x['regrade']==[1] and x['probes']['touch']==0 for x in raw)
 assert set(p.name for p in O.parent.iterdir())=={'tasks'} and len(list(O.iterdir()))==400
 r=(D/'REPORT.md').read_text(); assert re.findall(r'^## (\d)\.',r,re.M)==list('12345') and 'Frozen delivery report' in r and 'Final frozen validation is pending' not in r
 for f in [D/'REPORT.md',D/'EVIDENCE.md',D/'PIPELINE.md']:
  for k in re.findall(r'\[[^\]]+\]\(([^\s\)]+)\)',f.read_text()):
   assert (f.parent/k).exists(),(f.name,k)
 assert sum(p.stat().st_size for p in D.rglob('*') if p.is_file())<20_000_000
 print('All 400 hashes agree across package, harness sources, manifest, frozen reviews and validation.',identity)
if __name__=='__main__':check()
PY
python3 verify_bundle.py
cat >> /var/log/rsi/research/NOTES.md <<'EOF'
- 06:34–06:37 UTC: the same admitted-and-positive pool was selected with and without hard caps of 24, 40 and 56 on commissioning/calibration work, in addition to the existing per-signature ranking. On the frozen receipts the uncapped choice took 61 devices over 49 coarse structure signatures. A cap of 40 retained 38 signatures and replaced 21 device slots with 2 compiler, 5 field-SQL, 6 field-compiler, 2 PostScript, 3 field-performance, 2 field-optimization and 1 SQLVM task. A cap of 24 would replace 37 and dip further into simple planning/optimization arms. A transferred C-reading solver succeeding 6/6 was concrete evidence for limiting concentration; neither ordinal rankings nor pending Qwen trials measure its graded effect. Two further migration solves arrived around 06:34, yielding 346 resolved, three historical wrong, 182 open and 318 controller-lost/other.
- New production queues were closed by 06:36, local assessment writers allowed to drain, then suspended before the last single selection. Sampling processes and both served models were left in place. One last completed genuine official admission was recovered from its original source. At 06:37:03 the frozen full output passed format 400/400 and matched 400 independently re-read original harness task.json/format receipts. All 400 current integrated local reviews were positive, zero negative, 390 had fresh/differential checks, 56 had an additional delayed full recheck. 400 known distinct problem groups, largest 1,592,522 bytes/46 files, no validation issues. Portfolio check hash 6d8414ac250215bd1a8e1be160434ee2c2114f0e152161c3a470450ab4588a69. Original CLI diagnostics, port parity and actual scope vetoes were not overridden to force any particular repair into the delivery.
- 06:38–06:40: regenerated and cross-referenced the frozen manifest, unabridged original mechanical receipts and per-edition review provenance. Across the complete pool: 2,903 written/derived entries, 1,570 current packages, 1,559/1,568 admission and 1,085/1,184 integrated specification passes (2 and 386 current packages respectively outside the checked denominators). On the actual 400 frozen editions, 76 had at least one rollout launch; 1 was finished and solved, 105 live, 66 neutral other at the 06:38 cutoff. The 06:39 saved live trajectories had median seven assistant turns with tool calls across all open editions and ten across exact delivery opens (p90 27, max 41 for the latter). These counts and launch ages are not outcomes. Started a further copy-only stock admission on eight prespecified family samples not represented among the 56 previous replicates.
EOF