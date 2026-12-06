"""Evaluate a deployment filter with the native jq engine and compare to workstation semantics."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics,profiles
SEEDS=__SEEDS__
STAGES=__STAGES__
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)
def one(seed,level):
    payload=canon(profiles.make(seed,level))
    if len(payload.encode())>1048576:raise ValueError('job exceeds published input cap')
    expected=semantics.compute(json.loads(payload))
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d,0o755)
        ret=subprocess.run(['jq','-c','-L',d,'-f','/work/filter.jq'],cwd=d,input=payload+'\n',text=True,encoding='utf-8',
                            user=65534,group=65534,extra_groups=(),capture_output=True,timeout=90,
                            env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','HOME':d})
    if ret.returncode:raise ValueError(f'jq exited {ret.returncode}: {ret.stderr[-850:]}')
    actual=json.loads(ret.stdout)
    if canon(actual)!=canon(expected):raise ValueError(f'filter returned {str(actual)[:400]}, expected {str(expected)[:400]}')
    return payload,expected
def main(capture=False):
    distinct=set()
    for i,(seed,level) in enumerate(zip(SEEDS,STAGES)):
        try:x,y=one(seed,level)
        except Exception as exc:raise RuntimeError(f'case {i+1}, seed={seed} level={level}') from exc
        distinct.add(canon(y))
        if capture and i==0:
            (Path('/capture')/'example.json').write_text(json.dumps(json.loads(x),indent=1)+'\n')
            (Path('/capture')/'example-result.json').write_text(json.dumps(y,indent=1)+'\n')
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct))))
    print(f'{len(SEEDS)} inputs passed')
if __name__=='__main__':main()
