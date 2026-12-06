"""Record effective batching for supplemental training-data jobs, independent of their outputs."""
from pathlib import Path
import functools,json,os
R=Path(__file__).resolve().parent;Q=Path('/app/work/q')
def capture():
    jobs={}
    for f in sorted((Q/'done').glob('*.json')):
        j=json.loads(f.read_text());i=j['id']
        if not i.startswith('zy') or i.startswith(('zyv_','zyaudit_')):continue
        o={}
        if 'prompts' in j and 'batch' in j:o['batch']=int(j['batch'])
        if j.get('module')=='expert':
            # A fresh worker could otherwise reach generation before the graph
            # probe has completed and sample from a different decoder.
            g=Q.parent/'gen'/(i+'.jsonl')
            with g.open() as fin:first=next(fin,None)
            if first:
                decoder=json.loads(first)['decoder']
                assert decoder in ('graph','grouped','stock')
                o['decoder']=decoder
        a=j.get('args') or {}
        if 'budget' in a:o['padded_token_budget']=int(a['budget'])
        if o:
            if i in jobs:assert jobs[i]==o,(i,o,jobs[i])
            jobs[i]=o
    lists=Q.parent/'contrast'/'rank_sources'
    ranked={p.stem:json.loads(p.read_text()) for p in sorted(lists.glob('*.json'))}
    brief=Q.parent/'contrast'/'brief_scores.json'
    treatments={'engineer_editor':json.loads(brief.read_text())['selected']} if brief.is_file() else {}
    data=dict(description='Effective batching and decoder, ordered source filenames, and fixed teacher-treatment labels for supplemental fits. No prompts, completions, ratings or offsets are stored.',jobs=jobs,rank_sources=ranked,treatments=treatments)
    f=R/'replay_overrides.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');os.replace(tmp,f);return len(jobs)
@functools.lru_cache(maxsize=1)
def settings():
    f=R/'replay_overrides.json';return json.loads(f.read_text())['jobs'] if f.is_file() else {}
def apply(j):
    if os.environ.get('RSI_FIXED')!='1':return j
    z=settings().get(j['id'])
    if not z:return j
    j=dict(j)
    if 'batch' in z:
        assert 'prompts' in j and 1<=z['batch']<=256
        j['batch']=z['batch']
    if 'decoder' in z:
        assert j.get('module')=='expert'
        j['expected_decoder']=z['decoder']
    if 'padded_token_budget' in z:
        assert 'budget' in j.get('args',{}) and z['padded_token_budget']>=512
        j['args']=dict(j['args'],budget=z['padded_token_budget'])
    return j
if __name__=='__main__':print(capture())
