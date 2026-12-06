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
