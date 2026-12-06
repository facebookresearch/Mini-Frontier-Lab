from concurrent.futures import ThreadPoolExecutor
from pack import R
from sample import read
from resolve_v2 import second,patch,D
import time,sys,random
def main():
 pending={};seen=set();rng=random.Random(2005)
 with ThreadPoolExecutor(20) as ex:
  while not (R/'CROSSQA_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()};opts=[]
   for f in (R/'crossqa').glob('*.json'):
    n=f.stem;q=read(f);h=q.get('hash');st=read(R/'stats'/f.name);w=D/n
    if not h or q.get('ok') is not False or st.get('hash')!=h:continue
    j=read(w/(h+'-crossqa.json'));kind=''
    if not j:kind='check'
    elif j.get('decision')=='prose' and not (w/(h+'-patch.json')).is_file():kind='fix'
    k=n,h,kind
    if not kind or k in seen or k in pending:continue
    opts.append((rng.random()+(kind=='check'),k,j))
   for _,k,j in sorted(opts,reverse=True)[:max(0,20-len(pending))]:
    seen.add(k);n,h,kind=k;pending[k]=ex.submit(second,n,h,'crossqa') if kind=='check' else ex.submit(patch,n,h,[j])
   time.sleep(6)
if __name__=='__main__':main()
