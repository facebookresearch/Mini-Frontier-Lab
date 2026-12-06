cd /tmp/lab && cat > reshow.py <<'PY'
from release_review import demo,R
from sample import read
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
def main():
 seen=set()
 with ThreadPoolExecutor(5) as e:
  while True:
   for f in (R/'demorun').glob('*.json'):
    j=read(f);n=f.stem;st=read(R/'stats'/f.name);h=st.get('hash')
    if j.get('ok') is not False or j.get('revision')==2 or not h or h!=j.get('hash') or (n,h) in seen:continue
    seen.add((n,h));e.submit(demo,n,R/'cand'/n,st)
   time.sleep(10)
if __name__=='__main__':main()
PY
python3 - <<'PY'
from pathlib import Path
f=Path('demo_repair.py');s=f.read_text().replace('import time,os,json,tempfile,shutil','import time,os,json,tempfile,shutil,hashlib').replace("h=j.get('hash')","h=j.get('hash');sig=hashlib.sha256(f.read_bytes()).hexdigest()").replace('(n,h) in seen','(n,h,sig) in seen').replace('seen.add((n,h))','seen.add((n,h,sig))');f.write_text(s)
PY
python3 -u reshow.py > logs/reshow 2>&1