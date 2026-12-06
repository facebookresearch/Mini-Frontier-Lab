"""Black-box device migration. Interpret both submitted representations through their public contracts."""
import json,os,sys,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import legacy,device,profiles
MODE='__MODE__'
if MODE=='compile':import runtime
else:import semantics
SEEDS=__SEEDS__
STAGES=__STAGES__
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def wire(x):return json.loads(canon(x))
def one(seed,level,capture=False):
    original=wire(profiles.make(seed,level))
    if not legacy.valid(original):raise ValueError('producer violates public legacy data model')
    source=bytes(legacy.encode(original))
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);os.chown(folder,65534,65534)
        inp=folder/'capture.bin';inp.write_bytes(source);inp.chmod(0o644)
        job=folder/'restored.json';target=folder/'image.bin'
        p=subprocess.run([sys.executable,'-B','/work/convert.py',str(inp),str(job),str(target)],cwd=d,user=65534,group=65534,extra_groups=(),
            capture_output=True,timeout=120,env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':d,'LC_ALL':'C.UTF-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        if p.returncode:raise ValueError(f'conversion exited {p.returncode}: {p.stderr[-650:]!r}')
        obj=json.loads(job.read_bytes());canon(obj)
        if not legacy.valid(obj) or bytes(legacy.encode(obj))!=source:raise ValueError('source description does not round-trip')
        payload=target.read_bytes();value=wire(device.read_image(payload,obj))
        if MODE=='compile':
            if not runtime.shape(obj,value):raise ValueError('target structure violates public contract')
            for q in runtime.probes(obj, seed^0x2a76634e8a53):
                if canon(runtime.run_source(obj,wire(q)))!=canon(runtime.run_target(value,wire(q))):raise ValueError('deployed target changes observable behavior')
        elif not semantics.accept(obj,value):raise ValueError('consumed deployment image is not a valid reconstruction')
        if capture:
            (Path('/capture')/'example-input.bin').write_bytes(source)
            (Path('/capture')/'example-job.json').write_text(json.dumps(obj,indent=1)+'\n')
            (Path('/capture')/'example-image.bin').write_bytes(payload)
            (Path('/capture')/'example-value.json').write_text(json.dumps(value,indent=1)+'\n')
        return source
def main(capture=False,extra=False):
    ss=([83357435455,194841116,3121923403,53018386491,322307420042,11926256880352,702178400631,109568812695] if extra else SEEDS)
    distinct=set()
    for i,seed in enumerate(ss):
        level=(i%4+1) if extra else STAGES[i]
        try:distinct.add(one(seed,level,capture and i==0))
        except Exception as exc:raise RuntimeError(f'seed={seed}, level={level}') from exc
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct))))
    print(f'{len(ss)} images converted correctly')
if __name__=='__main__':main()
