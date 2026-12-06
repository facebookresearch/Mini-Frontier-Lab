import sys, json, gzip, random
sys.path.insert(0,'/tests')
import verify
from pathlib import Path
HERE=Path('/tests')
exp=json.load(gzip.open(HERE/'expected.json.gz','rt')) if (HERE/'expected.json.gz').exists() else json.load(open(HERE/'expected.json'))
random.seed(938471)
fixtures=list(verify.cases())
def show(v,lim):
    if isinstance(v,(bytes,bytearray,memoryview)):
        b=bytes(v)
        try:
            s=b.decode('utf-8')
            if '\x00' in s: raise ValueError
        except Exception:
            s='(binary, %d bytes, hex) '%len(b)+b[:lim//2].hex()
    else: s=str(v)
    return s if len(s)<=lim else s[:lim]+'... [truncated, %d chars total]'%len(s)
def diffs(e,a,path='$',out=None):
    if out is None: out=[]
    if len(out)>=8: return out
    if isinstance(e,dict) and isinstance(a,dict):
        for k in e:
            if k not in a: out.append('%s.%s: missing in candidate (expected %s)'%(path,k,show(json.dumps(e[k]),200)))
            else: diffs(e[k],a[k],'%s.%s'%(path,k),out)
        for k in a:
            if k not in e: out.append('%s.%s: unexpected key in candidate (value %s)'%(path,k,show(json.dumps(a[k]),200)))
    elif isinstance(e,list) and isinstance(a,list):
        if len(e)!=len(a): out.append('%s: list length expected %d, candidate %d'%(path,len(e),len(a)))
        for i,(x,y) in enumerate(zip(e,a)): diffs(x,y,'%s[%d]'%(path,i),out)
    elif isinstance(e,str) and isinstance(a,str):
        if e!=a:
            el=e.splitlines(); al=a.splitlines()
            for i in range(max(len(el),len(al))):
                x=el[i] if i<len(el) else '<no line>'; y=al[i] if i<len(al) else '<no line>'
                if x!=y:
                    out.append('%s: text differs at line %d: expected %r, candidate %r'%(path,i+1,x[:300],y[:300])); break
    elif not verify.equivalent(a,e):
        out.append('%s: expected %s, candidate %s'%(path,show(json.dumps(e),300),show(json.dumps(a),300)))
    return out
fails=[]
for i,f in enumerate(fixtures):
    name=f.get('name',str(i+1))
    try:
        out=verify.exercise(f)
        out=json.loads(json.dumps(out))
        if verify.equivalent(out,exp[i]): continue
        fails.append((i,name,out,None))
    except Exception as e:
        fails.append((i,name,None,str(e)[-1500:]))
def size(f):
    return sum(len(verify.raw(v)) for v in f.get('files',{}).values())
order=sorted(fails,key=lambda t:size(fixtures[t[0]]))[:2]
rep=[]
for i,name,out,err in order:
    f=fixtures[i]
    rep.append('##### Fixture %r'%name)
    rep.append('--- input files in the working directory ---')
    budget=3500
    for fn,content in f.get('files',{}).items():
        s=show(content,max(300,min(1800,budget))); budget-=len(s)
        rep.append('[%s]\n%s'%(fn,s))
    rep.append('--- invocations (argv after the command name; stdin) ---')
    for st in f['steps']:
        rep.append('args=%s rc_expected=%s'%(json.dumps(st.get('args',[])),st.get('rc',0))+((' stdin='+show(st['stdin'],600)) if st.get('stdin') else ''))
    rep.append('--- reference result (stdout and checked files per invocation) ---')
    rep.append(show(json.dumps(exp[i],indent=1,ensure_ascii=False),3000))
    if err:
        rep.append('--- candidate failed ---'); rep.append(err[-1200:])
    else:
        rep.append('--- candidate result ---'); rep.append(show(json.dumps(out,indent=1,ensure_ascii=False),3000))
        rep.append('--- first differences ---'); rep.extend(diffs(exp[i],out))
print(json.dumps(dict(total=len(fixtures),failing=[t[1] for t in fails],report='\n'.join(rep))))
