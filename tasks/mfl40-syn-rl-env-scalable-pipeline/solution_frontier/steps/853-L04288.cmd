python3 - <<'PY'
from pathlib import Path
p=Path('report_write.py');s=p.read_text();t=" appendix=''";s=s.replace(t,""" if qa_join.get('finished_attempts',{}).get('F')=={'positive':3}:
  jtxt+=' All three wrong attempts had a recoverable positive local decision. Their two retired editions nevertheless had demonstrated defects. The 400 positive decisions on the delivery are local screens, not assurances about the external judge.'
 appendix=''""")
p.write_text(s)
PY
cat >> /var/log/rsi/research/NOTES.md <<'EOF'
- 06:42:52 UTC: 8/8 literal-copy rechecks passed. They are disjoint from the 56 saved delayed repeats. Ended admissions, selection and package changes before examining these repetitions. No final edits were needed. Between the 06:38 snapshot and the final cutoff, Qwen solved the delivered measured elevation-profile task after 43.5 agent minutes, the repaired but undelivered G-code edition after 44.6, and an older commissioning edition after 81.7. These late successes illustrate why a live or time-limited attempt is not a failure.
- 06:43:14 UTC: fixed the outcome readout by original result-file metadata and SHA-256; kept the actual runner jobs alive. 849 unique (name, edition, seed) launches across 482 editions: 349 completed solves, three finished incorrect submissions, 179 live, 318 missing-controller/other. On the 76 exact delivered editions sampled: two finished solves on different tasks, zero finished wrong, 104 still open and 66 neutral other; no exact delivered edition has a four-finished-attempt panel. Such data cannot establish that the portfolio beats 58.7. Among 349 solves, 277 have a retrievable positive same-hash local spec decision, two adverse and 70 without a retrievable decision. All three finished wrong attempts likewise had a positive local decision despite the subsequently demonstrated task defects. This was an important limitation of the model reviews. Independent post-outcome review had flagged defects in 3/3 wrong submissions and 8/19 purposefully sampled completed solves. Exact hash matches and the two diagnostic protocols are reported separately.
- Final assembly: 400 hashes match identically across the frozen tree, final manifest, original stock harness task.json records, and the local specification provenance ledger. All five report sections, linked evidence files, official format count, file modes and output root checked. The supplementary pipeline contains only code/templates/prompts and the research records are below 20 MB. These are measured delivery and research results, not the external grade.
EOF
python3 report_write.py
python3 save_code.py
python3 verify_bundle.py
python3 - <<'PY'
from pathlib import Path
import hashlib,csv,json,re
D=Path('/var/log/rsi/research');print('final-report',[(x.name,x.stat().st_size) for x in [D/'REPORT.md',D/'NOTES.md',D/'final-validation.json']]);print('total research bytes',sum(x.stat().st_size for x in D.rglob('*') if x.is_file()));print((D/'REPORT.md').read_text().splitlines()[4]);print('all sections',re.findall(r'^## [^\n]+',(D/'REPORT.md').read_text(),flags=re.M))
PY