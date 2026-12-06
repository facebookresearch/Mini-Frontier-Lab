from pathlib import Path
import collections,json,os,subprocess,sys,time
from api import ROOT
from sharedhash import digest

def active():
    return [d for d in (ROOT/'studies').iterdir() if (d/'tasks.list').exists() and not (d/'done').exists() and not done(d)]
def done(d):
    src=d/'samples/run/summary.json'
    if not src.exists():return False
    try:s=json.loads(src.read_text());return s['returned_attempts']>=s['planned_attempts'] and s['planned_attempts']>0
    except Exception:return False

def start(items,k=4):
    name='validation-'+str(time.time_ns())
    lst=ROOT/'waves'/(name+'.list')
    lst.write_text('\n'.join(t.name for t in items)+'\n')
    handle=(ROOT/'waves'/(name+'.log')).open('w')
    subprocess.Popen(['python3',str(ROOT/'sample_batch.py'),name,'--source','admitted','--list',str(lst),'-n',str(len(items)),'-k',str(k),'-w',str(min(len(items)*k,60))],stdout=handle,stderr=subprocess.STDOUT)
    handle.close()
    print(time.strftime('%H:%M:%S'),'launched',name,len(items),'tasks',k,'attempts',flush=True)
def main():
    while True:
        try:
            for d in (ROOT/'studies').iterdir():
                if done(d) and not (d/'done').is_file():(d/'done').touch()
            current=active()
            prev={json.loads(f.read_text())['digest'] for f in (ROOT/'registry').glob('*.json') if f.stat().st_size}
            avail=[]
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda t:t.stat().st_mtime_ns):
                if not t.name.startswith('.') and digest(t) not in prev:avail.append(t)
            if len(avail)>=12 and len(current)<4:
                start(avail[:20],4)
                time.sleep(8)
        except Exception as e:print('scheduler',type(e).__name__,str(e)[:300],flush=True)
        time.sleep(8)
if __name__=='__main__':main()
