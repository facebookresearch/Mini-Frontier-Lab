"""Assemble /var/log/rsi/research/REPORT.md: sections 1-2 (kept as written), section 3 (generated tables + narrative),
section 4 (generated delivery table + narrative), section 5, appendix.   python3 build_report.py"""
import subprocess, re
from pathlib import Path
R=Path('/var/log/rsi/research'); P=R/'parts'
cur=(R/'REPORT.md').read_text()
keep=P/'sec12.md'
if not keep.exists():
    cut=cur.find('\n## 3.')
    keep.write_text(cur if cut<0 else cur[:cut])
def run(*cmd):
    return subprocess.run(['python3',*cmd],cwd='/tmp/forge',stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True).stdout
import json
NUMS=json.loads(run('late_numbers.py'))
def fill(t):
    for k in sorted(NUMS,key=len,reverse=True): t=t.replace('{'+k+'}',str(NUMS[k]))
    left=re.findall(r'\{[A-Z0-9_]+\}',t)
    if left: print('WARNING unfilled',left)
    return t
head=fill(keep.read_text().rstrip())+'\n'
tabs=run('report_tables.py')
titles=[('**Funnel per writing method**','**Table 3.1 — funnel per writing method**'),
        ('**Admitted candidates by coverage class (current files) and own-judge verdict on the current text**','**Table 3.2a — admitted candidates by coverage class (current files) and own-judge verdict on the current text**'),
        ('**Admitted candidates: coverage class by writing method**','**Table 3.2b — admitted candidates: coverage class by writing method**'),
        ('**Own judge by text version','**Table 3.3a — own judge by text version'),
        ('**Spec loop: candidates','**Table 3.3b — rewrite loop: candidates'),
        ('**Rewritten candidates with','**Table 3.3c — rewritten candidates with'),
        ('**Qwen3.8-27B agent attempts','**Table 3.4 — Qwen3.8-27B agent attempts'),
        ('**Method M (case mining) outcomes**','**Table 3.5 — method M (case mining) outcomes**')]
for a,b in titles:
    if a not in tabs: print('WARNING title missing',a)
    tabs=tabs.replace(a,b)
sec3=("\n\n## 3. Methods tried, with numbers\n\n"
      "All numbers are from the pipeline's own records (`report_tables.py`, `agtab.py`, `jtab.py`); nothing is typed by hand in the tables. "
      "\"Admitted\" = passes the harness admission check (build offline, reference passes twice, untouched environment fails twice, regrade) at the current files. "
      "\"Own judge\" = my DeepSeek judge with `judge_prompt3` (section 2); the grader's judge could not be called. "
      "\"27B\" = Qwen3.8-27B run as an agent through `/app/harness/sample.sh` (100 steps); only finished attempts are counted, attempts cut by a run's wall-clock limit are not counted as failures, "
      "so the finished attempts are the ones that got model time first (3.6 shows what the cut removed).\n\n### 3.1 Tables\n\n"+tabs.strip()+"\n\n"+fill((P/'sec3_narrative.md').read_text().strip())+"\n")
late=P/'sec3_late.md'
if late.exists(): sec3+="\n"+fill(late.read_text().strip())+"\n"
sec4="\n\n## 4. What was delivered and why\n\n"+run('sec4_tables.py').strip()+"\n\n"+fill((P/'sec4_narrative.md').read_text().strip())+"\n"
sec5="\n\n"+fill((P/'sec5.md').read_text().strip())+"\n"
app="\n\n## Appendix: first-text findings and own-judge table by class (`jtab.py`, final state)\n\n```\n"+run('jtab.py').strip()[:6000]+"\n```\n"
(R/'REPORT.md').write_text(head+sec3+sec4+sec5+app)
print('REPORT.md',len((R/'REPORT.md').read_text()),'bytes')
