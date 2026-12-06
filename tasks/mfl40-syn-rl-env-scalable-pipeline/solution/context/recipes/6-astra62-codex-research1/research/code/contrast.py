"""Resolve real ambiguity by authoring a single semantic contrast, executing both sides and letting a separate judge inspect the actual revision."""
from live import *
from structured import call
from rawquality import chunks,PROMPT
from audit import footer
from sealing import duplicate_intro
from samplefacts import facts,base
from artifactmap import issues,extrarole
from lintpublic import flags
import ast,concurrent.futures as F,xml.etree.ElementTree as ET,tempfile
for sub in ('semready','semwork','semmeta','sem-admit','sempool','semreview'):(R/sub).mkdir(exist_ok=True)
def distance(a,b):
    if type(a)!=type(b):return 1
    if isinstance(a,dict):return len(a.keys()^b.keys())+sum(distance(a[k],b[k]) for k in a.keys()&b.keys())
    if isinstance(a,list):
        if len(a)==len(b):return sum(distance(x,y) for x,y in zip(a,b))
        if abs(len(a)-len(b))==1:
            short,long=(a,b) if len(a)<len(b) else (b,a)
            return min(1+sum(distance(x,y) for x,y in zip(short,long[:j]+long[j+1:])) for j in range(len(long)))
        return abs(len(a)-len(b))+3
    return int(a!=b)
def parse(m,x):
    assert 0<len(x)<3500
    if m in ('flowxml','xslt'):
        def tree(e):return {'tag':e.tag,'attrs':dict(e.attrib),'text':(e.text or '').strip(),'children':[tree(c) for c in e]}
        return x,tree(ET.fromstring(x))
    if m=='sed':
        if not x.endswith('\n'):x+='\n'
        assert all(c=='\n' or c=='\t' or 32<=ord(c)<=126 for c in x)
        return x,x.splitlines()
    val=json.loads(x);return val,val
def create(p,m,s,taskwork,out):
    q=read(R/'qstraight'/s/(digest(p)+'.json'),{});qv=q.get('verdicts',[])
    old=(p/'instruction.md').read_text().split(footer(m,s),1)[0];model=(p/'environment/work/model.py').read_text()
    t=ast.parse(model)
    if ast.get_docstring(t):model='\n'.join(model.splitlines()[t.body[0].end_lineno:])
    ex=next(iter((p/'environment/work').glob('example.*')),None);fp=facts(p)
    msg='DOMAIN: '+(R/'ideas'/s).read_text().split('|',1)[-1]+'\nNATIVE INTERFACE:\n'+footer(m,s)+'\nNO-DOCSTRING NORMATIVE CODE:\n'+model[:26700]+'\nOriginal claims (fallible):\n'+old[:6300]+'\nIndependent allegation (fallible):\n'+json.dumps(qv)[:1200]+'\nInput observations, not universal limits:\n'+json.dumps(fp)[:3000]+'\nExisting public example:\n'+(ex.read_text()[:2200] if ex else '')
    j,_=call([dict(role='system',content=(R/'contrast.prompt').read_text()),dict(role='user',content=msg)],['status','ticket','A','B','motivation'],limit=3200,budget=0,temp=.29,engine='q')
    return j
def one(p):
    m=method(p.name);s=p.name;org=digest(p);w=R/'semwork'/s;review=R/'semreview'/s;review.mkdir(exist_ok=True);meta=R/'semmeta'/(s+'.json')
    if meta.exists():return
    try:
        if w.exists():shutil.rmtree(w)
        shutil.copytree(p,w);ft=footer(m,s)
        c=read(review/'author.json')
        if not c:c=create(p,m,s,w,review);js(review/'author.json',c)
        if c['status'].strip().upper()!='WRITE':raise ValueError('author dropped: '+c['motivation'][:180])
        ticket=c['ticket'].strip().split(ft,1)[0].strip();assert len(ticket)>140 and not flags(ticket)
        xs=[];trees=[]
        for arg in ('A','B'):
            v,tr=parse(m,c[arg].strip() if m!='sed' else c[arg]);xs.append(v);trees.append(tr)
        diff=distance(*trees)
        if not 1<=diff<=2:raise ValueError('contrast does not isolate one decision: '+str(diff))
        te=w/'tests';pu=w/'environment/work';additional={'method':m,'jobs':xs};js(te/'contrast.json',additional);shutil.copy(R/'contrast_eval.py',te/'contrast_eval.py')
        with tempfile.TemporaryDirectory(dir=R/'work') as temp:
            local=Path(temp)/'host';shutil.copytree(pu,local)
            z=subprocess.run(['docker','run','--rm','--read-only','--network=none','--cpus=1','--memory=1200m','--pids-limit=48','--tmpfs','/tmp:rw,exec,mode=1777,size=75m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(local)+':/work','-v',str(te)+':/tests:ro','-v',str(w/'solution')+':/opt/reference:ro',base(m),'sh','-ec','sh /opt/reference/solve.sh; python3 /tests/contrast_eval.py /tests/contrast.json'],capture_output=True,timeout=95)
            if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-680:])
            outs=json.loads(z.stdout)
        if m in ('flowxml','xslt'):
            if ET.canonicalize(outs[0])==ET.canonicalize(outs[1]):raise ValueError('no observable XML change')
        elif outs[0]==outs[1]:raise ValueError('no observable change')
        assert max(len(json.dumps(v)) for v in outs)<14500
        js(pu/'contrast.json',{'purpose':'One changed input decision and its two results in decoded host order.','first':{'input':xs[0],'result':outs[0]},'second':{'input':xs[1],'result':outs[1]}})
        (w/'instruction.md').write_text(ticket+'\n\n'+ft+'\n\nThe two records in `/work/contrast.json` are an additional worked pair. Each shows a complete input and its corresponding result.\n')
        duplicate_intro(w,m);g=te/'verify.py';g.write_text(g.read_text()+"\nfrom contrast_eval import allcases as _contrast\n_contrast('/tests/contrast.json')\n")
        assert not issues(w,m,ft) and not extrarole(ticket)
        js(review/'measure.json',dict(distance=diff,gold_bytes=list(map(lambda v:len(json.dumps(v)),outs))))
        # Exact whole-task no-hints independent pass, with explicit requirement to check both witnesses against actual domain.
        votes=[]
        for j,part in enumerate(chunks(w)):
            vote,_=call([dict(role='system',content=PROMPT+' Independently inspect both newly published contrasting examples for legality under the original domain, whether the supplied explanation fits the actual calculations, and whether any prose conceals a semantic defect. Use concrete evidence.'),dict(role='user',content=part)],['status','reason'],limit=1300,budget=0,temp=.10,engine='q');votes.append(vote)
        ok=all(z['status'].strip().upper()=='PASS' for z in votes)
        js(review/'independent.json',votes);dg=digest(w)
        if ok:shutil.copytree(w,R/'semready'/s)
        js(meta,dict(ok=ok,dg=dg,orig=org,s=s,method=m,route='contrast-pair',edit_distance=diff,reason=votes));print('CONTRAST',s,ok,flush=True)
    except Exception as e:
        js(meta,dict(ok=False,s=s,orig=org,method=m,reason=str(e)[-730:]));print('CONTRASTERR',s,str(e)[-120:],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(16);seen=set()
    while True:
        qs=read(R/'selection/manifest.json',{}).get('rows',[]);arr=[]
        for q in qs:
            s=q['s'];m=q['m'];p=R/'admitted'/s
            if s in seen or (R/'semmeta'/(s+'.json')).exists() or m not in ('sed','flowxml','irsql','irjq','xslt','printps','make'):continue
            if len((p/'environment/work/model.py').read_bytes())>34000:continue
            bad=read(R/'qstraight'/s/(q['dg']+'.json'),{}).get('ok') is False;arr.append((q['final'],not bad,-q['p'],s,p))
        for *_,p in sorted(arr)[:max(0,22-ex._work_queue.qsize())]:
            if len(seen)>=95:break
            seen.add(p.name);ex.submit(one,p)
        time.sleep(10)
