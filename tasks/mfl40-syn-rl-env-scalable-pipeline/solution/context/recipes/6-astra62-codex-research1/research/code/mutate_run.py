"""In-container mutation analysis on the public policy; promote only newly discriminating domain inputs."""
import ast,contextlib,copy,sys,os,signal,random,itertools,json,collections,time
from pathlib import Path
sys.path.insert(0,'/project/tests');import model,fixtures
m=os.environ['METHOD'];r=random.Random(529)
def norm(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'))
def dead(*args):raise TimeoutError('bounded mutation evaluation')
signal.signal(signal.SIGPROF,dead)
def bounded(fn,d):
    signal.setitimer(signal.ITIMER_PROF,.16)
    try:return fn(d)
    finally:signal.setitimer(signal.ITIMER_PROF,0)
if m in ('flowxml','xslt'):
    import xml.etree.ElementTree as ET
    def rep(e):
        c=lambda t:t if t and t.strip() else ''
        return [e.tag,sorted(e.attrib.items()),c(e.text),[[rep(ch),c(ch.tail)] for ch in e]]
    def value(mod,d):return norm(rep(ET.fromstring(mod.transform(d))))
elif m=='sql':
    from checklib import bag,normdb
    sc=Path('/project/tests/schema.sql').read_text()
    def value(mod,d):return norm(bag(mod.report(normdb(sc,d))))
elif m=='trigger':
    from checker import bag
    def value(mod,d):return norm([bag(mod.replay([tuple(x) for x in d[:k]])) for k in range(len(d)+1)])
elif m=='sed':
    def value(mod,d):return mod.rewrite(d)
else:
    def value(mod,d):return norm(mod.evaluate(copy.deepcopy(d)))
source=Path('/project/tests/model.py').read_text();tree=ast.parse(source)
top={getattr(n,'name',''):n for n in tree.body if isinstance(n,ast.FunctionDef)}
skip={'cases','decode_element','encode_element','xml_text','_part','_word','_filter','_affix','_subst'}
targets=[]
def add(n,k,pos,v,why):targets.append((n,k,pos,v,why))
mapping={ast.Lt:[ast.LtE,ast.Gt],ast.LtE:[ast.Lt,ast.GtE],ast.Gt:[ast.GtE,ast.Lt],ast.GtE:[ast.Gt,ast.LtE],ast.Eq:[ast.NotEq],ast.NotEq:[ast.Eq],ast.In:[ast.NotIn],ast.NotIn:[ast.In]}
for nm,n in top.items():
    if nm in skip:continue
    for t in ast.walk(n):
        if isinstance(t,ast.Compare):
            for j,o in enumerate(t.ops):
                for v in mapping.get(type(o),[]):add(t,'ops',j,v(),f'line {t.lineno}: {type(o).__name__} to {v.__name__}')
        elif isinstance(t,ast.If):
            if not any(isinstance(x,(ast.Break,ast.Continue)) for x in ast.walk(t)):
                add(t,'test',None,ast.Constant(False),f'line {t.lineno}: omit conditional branch')
        elif isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and t.func.id in ('min','max','sorted','enumerate'):
            if t.func.id in ('min','max'):add(t,'func',None,ast.Name('max' if t.func.id=='min' else 'min',ast.Load()),f'line {t.lineno}: swap min/max')
            elif t.func.id=='sorted' and len(t.args)==1 and not t.keywords:add(t,'func',None,ast.Name('list',ast.Load()),f'line {t.lineno}: omit ordering')
        elif isinstance(t,ast.BoolOp):add(t,'op',None,ast.Or() if isinstance(t.op,ast.And) else ast.And(),f'line {t.lineno}: and/or')
        elif isinstance(t,ast.BinOp) and isinstance(t.op,(ast.Add,ast.Sub)):
            add(t,'op',None,ast.Sub() if isinstance(t.op,ast.Add) else ast.Add(),f'line {t.lineno}: flip arithmetic sign')
        elif isinstance(t,ast.Constant) and type(t.value)==int and abs(t.value)<=10 and hasattr(t,'lineno'):
            add(t,'value',None,t.value+1,f'line {t.lineno}: literal {t.value} to {t.value+1}')
r.shuffle(targets);targets=targets[:85];modlist=[]
for node,k,j,v,why in targets:
    old=getattr(node,k) if j is None else getattr(node,k)[j]
    if j is None:setattr(node,k,v)
    else:getattr(node,k)[j]=v
    try:
        ast.fix_missing_locations(tree);co=compile(tree,'<policy mutation>','exec');ns=type(sys)('mutation');exec(co,ns.__dict__);modlist.append((ns,why))
    except Exception:pass
    finally:
        if j is None:setattr(node,k,old)
        else:getattr(node,k)[j]=old
start=time.process_time();cache=set();base=[]
def record(a,origin):
    serial=norm(a)
    if len(serial)>50000 or serial in cache:return None
    cache.add(serial)
    try:v=bounded(lambda d:value(model,d),a)
    except Exception:return None
    return [a,v,origin]
for a in list(itertools.islice(fixtures.cases(714392),70)):
    v=record(a,'shipped');base+=[v] if v else []
live=[];nb=0
def killed(mod,row):
    try:return bounded(lambda d:value(mod,d),row[0])!=row[1]
    except Exception:return True
for k,(mod,why) in enumerate(modlist):
    if time.process_time()-start>16:break
    nb+=1
    if not any(killed(mod,x) for x in base):live.append((mod,why))
live0=len(live)
extra=[]
if live:
    extra_raw=[]
    wp=Path('/challenge/extra.json')
    if wp.is_file():
        for z in json.loads(wp.read_text()):
            if z.get('pass') and 'data' in z:extra_raw.append((z['data'],'independent public proposal'))
    for seed in [90263,334456,787529,30519,74331,345678,912473,119551,385730,189312,77532,168005,32124]:
        try:
            for a in itertools.islice(fixtures.cases(seed),65):extra_raw.append((a,'original generator seed '+str(seed)))
        except Exception:pass
        if len(extra_raw)>600:break
    r.shuffle(extra_raw)
    for a,origin in extra_raw:
        if time.process_time()-start>32 or not live or len(extra)>=7:break
        row=record(a,origin)
        if not row:continue
        hit=[(mod,why) for mod,why in live if killed(mod,row)]
        if hit:
            live=[x for x in live if x not in hit];extra.append(dict(data=a,origin=origin,kills=[why for _,why in hit]))
print(json.dumps(dict(base_cases=len(base),evaluated=nb,baseline_killed=nb-live0,survived_initial=live0,extra_killed=live0-len(live),extra=extra,cpu=round(time.process_time()-start,3)),ensure_ascii=True))
