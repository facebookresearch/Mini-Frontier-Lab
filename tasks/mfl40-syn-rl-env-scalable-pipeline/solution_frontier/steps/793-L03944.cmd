python3 - <<'PY'
from pathlib import Path
p=Path('report_write.py');s=p.read_text().replace("detail=mechanisms()","""detail=mechanisms()
 cap=read(LOG/'device-cap-ablation.json');pol=cap.get('policies',{});capread=''
 if pol:
  capread='As a sensitivity check, keep the same specifications, admissions, semantic groups and task scores, then cap only the device-inversion family. '+table(['Max devices','actual devices','distinct coarse signatures','slots replaced vs uncapped','Qwen solved/finished','open','other'],[[k,y['devices'],y['signatures'],y['changed_slots'],str(y['qwen']['S'])+'/'+str(y['qwen']['S']+y['qwen']['F']),y['qwen']['O'],y['qwen']['U']] for k,y in pol.items()]).join(['\\n\\n','\\n\\n'])+'The final cap is 40 of 400 because a source-reading solver transferred to all six tested devices in each of two arms. At the lower cap additional substitutes came from relatively easy families. This choice diversifies exposure; the non-random and mostly unfinished trials cannot establish which cap maximizes score. Measured replacements by family and cutoff: [device cap ablation](device-cap-ablation.json).'
""")
s=s.replace('{sel}\n\nCounts overlap','{sel}\n\n{capread}\n\nCounts overlap')
p.write_text(s)
PY
python3 -m py_compile report_write.py diversify.py cap_study.py
python3 - <<'PY'
from pathlib import Path
from time import strftime,gmtime
import re
R=Path('/tmp/lab')
keys=set()
for f in R.glob('*.py'):
 keys.update(re.findall(r"['\"]([A-Z][A-Z0-9_]+_STOP)['\"]",f.read_text()))
# Stop queues; active learner processes and the read-only OS census keep running.
for key in sorted(keys-{'HEALTH_STOP'}):
 (R/key).touch()
print(strftime('%H:%M:%S',gmtime()),'stopped intake for', len(keys-{'HEALTH_STOP'}),'queues; real runner processes continue')
PY