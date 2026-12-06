cat > quality_outcomes.py <<'PY'
"""Join authentic outcomes to exact-version preexisting review decisions. Keep missing historical votes and dependence explicit."""
from pathlib import Path
import csv,json
from collections import Counter,defaultdict
from pack import R
from sample import stats,read
from select_rules import qverdict
D=Path('/var/log/rsi/research')
def main():
 c=defaultdict(Counter);ed=defaultdict(set);vs=stats();historical=Counter()
 for (n,h),rz in vs.items():
  if not any(x in ('S','F') for _,x in rz):continue
  q=qverdict(n,h)[0];v='positive' if q is True else 'adverse' if q is False else 'unknown'
  for k,s in rz:
   if s in ('S','F'):c[s][v]+=1;ed[s].add((n,h))
 for f in (R/'failure-study').glob('*/*/*.json'):
  j=read(f);historical[str(j.get('state'))+':'+str(j.get('spec'))]+=1
 out=dict(utc=read(R/'REPORT-CUTOFF.json').get('utc'),finished_attempts={s:dict(a) for s,a in c.items()},versions_containing_outcome={k:len(v) for k,v in ed.items()},separate_post_outcome_reads=dict(historical),qualification='The same edition may have multiple attempts and both kinds of outcome. Current/recoverable independent receipts need that exact hash; missing historical receipts remain unknown. Reviews and launches were purposeful, and repair often retired a failing edition. Post-outcome reads are a distinct and selectively sampled panel; neither is the external quality judge.')
 (D/'quality-outcome-join.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
PY
python3 - <<'PY'
from pathlib import Path
p=Path('report_write.py');s=p.read_text();f=" appendix=''";s=s.replace(f,""" qa_join=read(LOG/'quality-outcome-join.json');jtxt=''
 if qa_join:
  jtxt='A separate [finished-outcome join](quality-outcome-join.json) classifies the matching surviving local review receipts. Among finished solves: '+str(qa_join['finished_attempts'].get('S',{}))+'; among finished wrong submissions: '+str(qa_join['finished_attempts'].get('F',{}))+'. Unknown means no qualifying matching review is recoverable. The post-outcome defect investigations used a different, deliberately selected sample.'
 appendix=''""");s=s.replace('Current selection ablation (same eligible pool, measured exact hashes):','{jtxt}\n\nCurrent selection ablation (same eligible pool, measured exact hashes):');p.write_text(s)
PY
python3 -m py_compile quality_outcomes.py report_write.py