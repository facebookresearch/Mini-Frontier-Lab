python3 - <<'PY'
from pathlib import Path
p=Path('evidence_ledger.py');s=p.read_text().replace("['qa','confirm','spec2','audit2','portqa','probe','demorun']", "['qa','confirm','spec2','audit2','portqa','crossqa','lateqa','probe','demorun','aged','scope']")
s=s.replace("dump(audits,header,", """for p in (R/'lineage-review').glob('*/*.json'):
  j=read(p);h=j.get('hash');dr=j.get('prior_reader');ref=j.get('fully_refuted');n=p.parent.name
  if h and dr and type(ref)==bool:qold[n,h,'measured-'+dr]=dict(task=n,hash=h,reader='measured-'+dr,decision='fully_refuted' if ref else 'upheld_or_unresolved')
 for p in (R/'diagnostic-crosswalk').glob('*/*/review.json'):
  j=read(p);n=p.parent.parent.name;h=p.parent.name
  if j.get('verdict'):qold[n,h,'diagnostic-format']=dict(task=n,hash=h,reader='diagnostic-format',decision=j['verdict'])
 dump(audits,header,""")
s=s.replace("compare=[selrow(", """fd=[]
 for n,h in sorted(keys.items()):
  sv=qverdict(n,h)[0];vr=[(r['reader'],r['decision']) for (nn,hh,dr),r in qold.items() if nn==n and hh==h]
  # Save only classification metadata, not generated instructions or private I/O.
  fd.append([n,h,sv,json.dumps(dict(sorted(vr)),sort_keys=True)])
 dump(LOG/'frozen-specification.tsv',['task','hash','integrated','individual_receipts'],fd)
 compare=[selrow(""")
p.write_text(s)
PY
python3 -m py_compile evidence_ledger.py
python3 - <<'PY'
from pathlib import Path
p=Path('/var/log/rsi/research/REPORT.md');s=p.read_text()
s=s.replace("Increasingly elaborate overlapping stages; first 400 only", "The first ~67 minutes produced per-family packaging and multiple independent pipelines; at +67m the working notes report switching from blocking check batches to a live admission/publishing worker. Later attempts layered diversity, fresh-input execution and selection checks. First 400 only")
s=s.replace("Fixed-time scheduling and four rechecks, output from +80m with final normal delivery +169m.", "Its scheduled overlap was explicit: first ~12m substrate/setup, briefs at +13m/+21m and writing/repair from +15m, first agent pilot at +36m, repeated validation throttling by +44m, proxy judge and first 112-folder export at +80m, XL rescue at +94m, instruction repair and further judgements by +139m. Four rechecks, final scheduled delivery +169m.")
p.write_text(s)
PY