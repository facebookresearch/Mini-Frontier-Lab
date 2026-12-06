"""Compare the offline archived CLI and the delivered source on identical isolated transactions."""
from pathlib import Path
import hashlib,json,random,os,shutil,subprocess,sys,tempfile,copy,time
D=Path(__file__).absolute().parent
sys.path.insert(0,str(D))
from cases import cases
from comparison import normalized
SLUG='__SLUG__'
ROOT=Path('/opt/portable-root')
CMD='/usr/local/bin/'+SLUG
PYTHON='/usr/local/bin/python3.12'
def raw(v):return v.encode() if isinstance(v,str) else bytes(v)
def srcdest(p):
    a=Path(p)
    if a.is_absolute() or '..' in a.parts or not a.parts:raise ValueError('fixture path outside working directory')
    return ROOT/'job'/a
def clear():
    for k in ['job','tmp']:
        p=ROOT/k
        if p.exists():shutil.rmtree(p)
        p.mkdir();os.chown(p,65534,65534);p.chmod(0o1777 if k=='tmp' else 0o755)
def stage(is_vendor):
    impl=ROOT/CMD[1:]
    impl.unlink(missing_ok=True)
    shutil.copyfile((D/'archive.native') if is_vendor else Path('/work/portable.py'),impl)
    impl.chmod(0o755 if is_vendor else 0o644)
    shutil.copyfile(D/'start.py',ROOT/'start.py')
def drop():
    os.chroot(ROOT);os.chdir('/job');os.setgroups([]);os.setgid(65534);os.setuid(65534)
def state():
    v={}
    for p in sorted((ROOT/'job').rglob('*')):
        key=p.relative_to(ROOT/'job').as_posix()
        if p.is_symlink():v[key]=('link',os.readlink(p))
        elif p.is_dir():v[key]=('directory',)
        elif p.is_file():v[key]=normalized(p.read_bytes())
    return v
def run(f,vendor):
    clear()
    for k,b in f.get('files',{}).items():
        p=srcdest(k);p.parent.mkdir(parents=True,exist_ok=True)
        for par in [p.parent,*p.parent.parents]:
            if par==ROOT:break
            os.chown(par,65534,65534)
        p.write_bytes(raw(b));os.chown(p,65534,65534)
    out=[]
    for s in f['steps']:
        argv=([CMD] if vendor else [PYTHON,'-SB','/start.py',CMD])+s.get('args',[])
        q=subprocess.run(argv,input=raw(s.get('stdin','')),capture_output=True,preexec_fn=drop,timeout=75,env={'PATH':'/usr/local/bin','HOME':'/job','TZ':'UTC','LC_ALL':'C.UTF-8','PYTHONHASHSEED':'0','PYTHONSAFEPATH':'1','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/tmp'})
        out.append((q.returncode,normalized(q.stdout),state()))
    return out
def variations(fs):
    # Additional local field records. Keep only transactions accepted normally by the real old implementation.
    ans=[];seen=set()
    for f in fs:
        if len(ans)>=10:break
        for key,payload in list(f.get('files',{}).items())[:5]:
            try:
                j=json.loads(raw(payload));assert isinstance(j,(dict,list))
            except Exception:continue
            def tweak(x,path=()):
                if isinstance(x,dict):return {k:tweak(v,path+(k,)) for k,v in reversed(list(x.items()))}
                if isinstance(x,list):
                    z=[tweak(v,path+(str(i),)) for i,v in enumerate(x)]
                    if len(z)>=2 and len(path)<=2:z=z[1:]+z[:1]
                    return z
                if type(x)==int and 0<abs(x)<100 and path:
                    if str(path[-1]).lower() in ('price','amount','offset','priority','weight','score','delta','value','duration','time','level','width','count','height','length','cost','size'):return x+1
                return x
            b=json.dumps(tweak(j),ensure_ascii=True,separators=(',',':'))
            if json.loads(b)==j or b in seen:continue
            seen.add(b);g=copy.deepcopy(f);g['files'][key]=b;ans.append(g);break
    return ans
def main(capture=False):
    src=Path('/work/portable.py')
    if not src.is_file():raise ValueError('missing /work/portable.py')
    compile(src.read_text(encoding='utf8'),str(src),'exec')
    random.seed(938471);fs=list(cases());vs=variations(fs)
    stage(True);jobs=[];expected=[];count=0
    try:
        for i,f in enumerate(fs+vs):
            obs=run(f,True)
            if i<len(fs) or all(o[0]==0 for o in obs):
                jobs.append(f);expected.append(obs);count+=int(i>=len(fs))
        stage(False)
        for i,(f,exp) in enumerate(zip(jobs,expected)):
            got=run(f,False)
            if got!=exp:
                first=next((j for j,(x,y) in enumerate(zip(got,exp)) if x!=y),0)
                raise ValueError('archived behavior differs for transaction '+str(i)+' step '+str(first)+': '+repr(got[first])[:400]+' versus '+repr(exp[first])[:400])
    finally:
        (ROOT/CMD[1:]).unlink(missing_ok=True);clear()
    if capture:print(json.dumps({'cases':len(fs),'new_transactions':count,'distinct':len({hashlib.sha256(repr(x).encode()).digest() for x in expected})}))
    else:print('Source agrees on all archived workflows')
if __name__=='__main__':main()
