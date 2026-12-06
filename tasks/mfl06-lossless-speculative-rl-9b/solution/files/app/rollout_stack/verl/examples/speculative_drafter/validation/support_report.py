from pathlib import Path
from safetensors import safe_open
import sys,json,numpy as np
p=Path(sys.argv[1]);weights=Path(sys.argv[2]) if len(sys.argv)>2 else Path('/app/rollout_stack/verl/verl/models/qwen35_mtp/model.safetensors')
with safe_open(weights,framework='np') as f:short=f.get_tensor('draft_vocab_ids')
mask=np.zeros(248320,bool);mask[short]=True
for arm in ('off','on'):
 count=0;outside=0;unique=set();arb_n=0;marb=0;nrow=0
 for f in sorted(p.glob(arm+'_[0-9].json')):
    for e in json.loads(f.read_text()):
        t=np.asarray(e['ids']);l=np.asarray(e['lp']);assert len(t)==len(l) and np.isfinite(l).all() and l.max()<=.0001
        bad=t[~mask[t]];count+=len(t);outside+=len(bad);unique.update(np.unique(bad).tolist());nrow+=1
        if e['tag'].startswith('text'):arb_n+=len(t);marb+=len(bad)
 print(arm,'completions',nrow,'outside shortlist',outside,'of',count,'distinct',len(unique),'arbitrary prompts',marb,'of',arb_n)
