python3 - <<'PY'
from pathlib import Path
p=Path('rollout_depth.py');p.write_text(p.read_text().replace("final={(j['task'],j['hash'])","final={(j['task'],j['sha256'])"))
p=Path('report_write.py');s=p.read_text().replace("old=(LOG/'REPORT.md').read_text();r1=old[old.index('## 1.'):old.index('## 2.')].strip()", "r1=(R/'recipe_review.tpl').read_text().strip()");p.write_text(s)
old=Path('/var/log/rsi/research/REPORT.md').read_text()
Path('recipe_review.tpl').write_text(old[old.index('## 1.'):old.index('## 2.')].strip()+'\n')
PY
python3 rollout_depth.py