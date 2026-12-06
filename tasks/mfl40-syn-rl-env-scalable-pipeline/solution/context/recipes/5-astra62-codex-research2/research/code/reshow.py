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
