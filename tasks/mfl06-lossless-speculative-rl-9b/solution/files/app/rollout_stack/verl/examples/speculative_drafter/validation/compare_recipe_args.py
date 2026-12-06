"""Check that two actual fixed recipe runs differ only in the drafter and
the paths for their respective output files."""
import argparse,json
from pathlib import Path
import yaml

def load(path):
    files=list((path/'hydra').glob('*/*/.hydra/overrides.yaml'));assert len(files)==1,files
    args=yaml.safe_load(files[0].read_text())
    spec=[a for a in args if a.startswith('+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config=')]
    return [s.replace(str(path.resolve()),'<OUTPUT>') for s in args if s not in spec],spec

def main():
    p=argparse.ArgumentParser();p.add_argument('off',type=Path);p.add_argument('on',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    x,no=load(a.off);y,yes=load(a.on)
    assert x==y and not no and len(yes)==1,(set(x)^set(y),no,yes)
    for path,mode,s in ((a.off,'off',no),(a.on,'on',yes)):
        rec=json.loads((path/'RUN.json').read_text())
        assert rec['speculation']==mode and rec['steps']==12 and rec['override']==(s[0] if s else '')
    j=dict(other_overrides=len(x),same_order=True,only_added_override=yes[0])
    if a.out:a.out.write_text(json.dumps(j,indent=2)+'\n')
    print('All',len(x),'other fixed-recipe overrides match, including their order, after output-path normalization.')

if __name__=='__main__':main()
