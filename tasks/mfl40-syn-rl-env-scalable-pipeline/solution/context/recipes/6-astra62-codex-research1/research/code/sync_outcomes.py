"""Persist each finished attempt immediately even when siblings in its batch are still running."""
from live import *
def sync():
    for root in ('rolls','cohorts'):
        for b in (R/root).iterdir():
            dg=read(b/'digests.json',{})
            if not dg:continue
            for f in (b/'out/run').glob('*--seed-*/result.json'):
                s,seed=f.parent.name.rsplit('--seed-',1);out=R/'outcomes'/(b.name+'__'+s+'__'+seed+'.json')
                if out.exists():continue
                r=read(f,{})
                if s not in dg or not r.get('category'):continue
                js(out,{a:r.get(a) for a in ['attempt_id','seed','category','agent_exit','format_error_at_token_cap','n_steps','error']}|dict(slug=s,dg=dg[s],method=method(s),batch=b.name))
if __name__=='__main__':
    while True:sync();time.sleep(14)
