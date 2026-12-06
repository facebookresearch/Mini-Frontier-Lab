cd /tmp/lab && cat > topic_gate.py <<'PY'
"""Drop disallowed topic briefs by name and short application description before authoring or publication."""
from author import R,deny
from pathlib import Path
import json,time,os,shutil
def sweep():
 bad=set((R/'exclude.txt').read_text().split()) if (R/'exclude.txt').exists() else set()
 for folder in ('ideas','extra','ideas-closed'):
  for p in (R/folder).glob('*.json'):
   try:ls=json.loads(p.read_text())
   except:continue
   if not isinstance(ls,list) or not all(isinstance(v,list) and len(v)>=3 for v in ls):continue
   safe=[]
   for v in ls:
    if deny.search(str(v[1])+' '+str(v[-1])):bad.add(str(v[1]))
    else:safe.append(v)
   if len(safe)<len(ls):
    q=p.with_suffix('.gate');q.write_text(json.dumps(safe));q.replace(p)
 for p in (R/'work').glob('*.info'):
  try:j=json.loads(p.read_text())
  except:continue
  if deny.search(p.stem+' '+str(j.get('idea',''))):bad.add(p.stem)
 for folder in ('raw','err','repair','work','cand','stats','modules','legacy_write','legacy_parents','archive','archive-guides','bridge','synth','campaign','sqlvm','portable','repo-drafts'):
  for p in (R/folder).glob('*'):
   if p.stem in bad or deny.search(p.stem):
    if p.is_dir():shutil.rmtree(p)
    else:p.unlink(missing_ok=True)
 if bad:
  f=R/'exclude.txt';data='\n'.join(sorted(bad))+'\n'
  if not f.is_file() or f.read_text()!=data:f.write_text(data)
if __name__=='__main__':
 while True:
  sweep();time.sleep(15)
PY
python3 -u topic_gate.py > logs/topic-gate 2>&1