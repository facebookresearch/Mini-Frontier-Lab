from packx import *
from single import only_code
from live import js,method,read
from sections import serialize
from cleanfiles import python
import random
def job(s):
    m=method(s);d=R/'rescue'/s;d.mkdir(exist_ok=True)
    required=['TICKET']+(['SCHEMA'] if m in ('trigger','sql') else [])+['CONTRACT','SCENARIOS','PROGRAM']
    api={'perf':'evaluate','inverse':'encode','synth':'interpret','xslt':'transform','jq':'evaluate','trigger':'replay','sql':'report'}[m]
    raw=(R/'raw'/(s+'.txt')).read_text()
    previous=[p for p in (R/'repairs'/s).glob('r*.txt') if len(p.read_text())>len(raw)//2]
    if previous:raw=sorted(previous)[-1].read_text()
    sec=parse(raw);sp=parse((R/(m+'.prompt')).read_text());problem=(R/'progress'/(s+'.err')).read_text()
    if len(sec)<2 or len(sec.get('CONTRACT',''))<300 or 'Author an' in sec.get('CONTRACT','')[:150] or 'Python module defining' in sec.get('CONTRACT','')[:90]:
        # Save compute for the hardest actually materialized implementations.
        (d/'skip').touch();return
    def clean():
        for k,fn in [('CONTRACT',api),('SCENARIOS','cases')]+([('PROGRAM','solve')] if m in ('perf','synth','inverse') else []):
            if k in sec:sec[k]=python(sec[k],fn)
    clean()
    for a in range(5):
        if (R/'candidates'/s).is_dir():return
        miss=[k for k in required if len(sec.get(k,'').strip())<36]
        if 'TICKET' in miss:sec['TICKET']=(R/'ideas'/s).read_text().split('|')[-1];miss.remove('TICKET')
        try:
            if not miss:
                with tempfile.TemporaryDirectory(dir=R/'work') as tm:
                    dest=Path(tm)/s
                    try:cap=buildx(s,serialize(sec),dest)
                    except Exception as e:problem=traceback.format_exc()[-3200:];raise
                    if not (R/'candidates'/s).exists():
                        dest.rename(R/'candidates'/s);(d/'final.txt').write_text(serialize(sec));js(R/'meta'/(s+'.json'),cap|dict(rescue=a))
                        print('RESCUED',s,a,flush=True)
                    return
        except Exception:pass
        if a==4:break
        if miss:part=miss[0]
        elif any(k in problem for k in ('fixtures.py", line','not enough behaviors','insufficient distinct','too few distinct','invalid source fixture','constructed source not valid','not valid source','no large workload','fixture has a table')):part='SCENARIOS'
        else:part='PROGRAM'
        for k,fn in [('CONTRACT',api),('SCENARIOS','cases')]:
            try:
                x=sec.get(k,'');compile(x,k,'exec')
                if 'def '+fn+'(' not in x:raise ValueError()
            except:part=k;break
        sy='You are debugging one file of an engineering project. Return only the COMPLETE revised file for '+part+'. Read actual diagnostics carefully. Keep the public specification consistent and preserve the original engineering objective. Do not simplify the task or discard challenging valid cases. No test recognition or precomputed answers. Fix failed behavior, not just the example. Do not return any other file. For XSLT use XPath/XSLT 1.0 with EXSLT only; for SQL, SQLite 3.40.1. If a fixture is outside a genuine public guarantee, repair that generator in the requested file with an equally substantive valid case.'
        msg='Project '+s+'\nRequired API for the file:\n'+sp.get(part,'')+'\nCurrent files:\n'+serialize(sec)+'\nActual failure:\n'+problem[-3200:]+'\nReturn just '+part+' as one complete file.'
        try:
            c=only_code(sy,msg,'d',a%2==1,16600,.29+.07*a)
            sec[part]=c;clean();(d/f'r{a}.txt').write_text(serialize(sec))
        except Exception as e:print('RESAPI',s,part,repr(e)[:120],flush=True)
    (d/'exhausted').write_text(problem[-3000:])
def main():
    (R/'rescue').mkdir(exist_ok=True);seen=set()
    ex=F.ThreadPoolExecutor(int(sys.argv[1]))
    while True:
        # Bounded scheduling: favor expensive-to-express deployments, not FIFO hundreds deep.
        seenfile={p.name for p in (R/'rescue').iterdir() if (p/'skip').exists() or (p/'exhausted').exists()}
        arr=[]
        for p in (R/'progress').glob('*.err'):
            s=p.stem;m=method(s)
            if s in seen or s in seenfile or (R/'candidates'/s).exists() or m not in ('xslt','trigger','jq','sql','perf','inverse','synth'):continue
            arr.append(({'xslt':0,'trigger':1,'jq':2,'synth':3,'sql':3,'inverse':4,'perf':4}[m],-min(len((R/'raw'/(s+'.txt')).read_text()),30000),s))
        arr.sort()
        for _,__,s in arr[:max(0,2*int(sys.argv[1])-ex._work_queue.qsize())]:
            seen.add(s);ex.submit(job,s)
        time.sleep(2)
if __name__=='__main__':main()
