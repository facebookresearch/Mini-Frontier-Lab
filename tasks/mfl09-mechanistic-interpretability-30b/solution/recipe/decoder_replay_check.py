"""Check recorded training-generation decoder choices and batching on a scratch fixed configuration."""
import collections,json,os,tempfile
from pathlib import Path
from unittest.mock import patch
import replaycfg as rc
def run():
    tally=collections.Counter();files=collections.Counter();R=rc.R;Q=rc.Q
    with tempfile.TemporaryDirectory() as td,patch.object(rc,'R',Path(td)),patch.dict(os.environ,RSI_FIXED='1'):
        rc.capture();rc.settings.cache_clear()
        seen=rc.settings()
        for f in sorted((Q/'done').glob('*.json')):
            j=json.loads(f.read_text());i=j['id']
            if i not in seen or 'decoder' not in seen[i]:continue
            job=rc.apply(dict(j,batch=1));assert job['batch']==j['batch']
            meta=(i,j['character'],j['seed'],j['policy'],j.get('max_new',2048),job['expected_decoder'])
            n=0
            with (Q.parent/'gen'/(i+'.jsonl')).open() as fin:
                for line in fin:
                    r=json.loads(line);assert tuple(r[k] for k in ('id','character','seed','policy','max_new','decoder'))==meta,i
                    n+=1
            assert n>0;files[meta[-1]]+=1;tally[meta[-1]]+=n
        rc.settings.cache_clear()
    assert files and sum(files.values())==sum('decoder' in v for v in seen.values())
    r=dict(scope='Supplemental generation jobs in the completed queue, excluding finalist screens, confirmation and installed-file audit. Only configuration metadata is reported.',
           matched_files=dict(files),matched_rows=dict(tally),fixed_run_waits_for_probe=True,
           settings_checked=['job ID','character','generation seed','teacher policy','token limit','decoder','job batch size'])
    (R.parent/'results/generation_replay_policy.json').write_text(json.dumps(r,indent=2)+'\n');return r
if __name__=='__main__':print(run())
