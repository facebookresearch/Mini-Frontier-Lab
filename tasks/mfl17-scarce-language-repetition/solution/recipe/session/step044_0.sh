mkdir -p /app/submission/{checkpoint,stream,train/code} && cd /app/submission && python3 - <<'EOF'
import json, shutil
from pathlib import Path
import numpy as np
run=Path('/app/runs/main'); sub=Path('/app/submission')
s=(run/'code/model.py').read_text()
a='''        if bounds is not None:
            from flash_attention import packed_attention
            y = packed_attention(q, k, v, bounds, T, window_size)
        else:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)'''
b='''        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)'''
assert s.count(a)==1
s=s.replace(a,b)
c='''        if targets is not None and self.training and loss_reduction == "mean" and self.config.softcap > 0:
            from train_xent import mean_ce
            return mean_ce(logits, targets, self.config.softcap)
'''
assert s.count(c)==1
s=s.replace(c,'')
(sub/'gpt_model.py').write_text(s)
ref=Path('/app/context/recipes/4-current-solution/recipe/submission/gpt_model.py').read_text()
print('gpt_model identical to recipe 4 reference:', ref.strip()==s.strip())
sroot=run/'stream'
stream=json.loads((sroot/'STREAM.json').read_text())
shutil.copy2(sroot/'STREAM.json',sub/'stream/STREAM.json')
tot=0
for name,pd in (('E','/data/pools/tok/E'),('S','/data/pools/final/S'),('R','/data/pools/final/R')):
    counts=None
    for i in range(len(stream['phases'])):
        a_=np.load(sroot/f'manifest/{name}_phase{i}.npy',mmap_mode='r')
        if counts is None: counts=np.zeros(a_.shape,np.int64)
        counts+=a_
    lens=np.diff(np.load(Path(pd)/'offsets.npy'))
    assert len(lens)==len(counts)
    if name=='E':
        assert not np.any(counts[np.load('/data/pools/final/E_excluded.npy')])
        assert counts.max()==1
    assert counts.max()<256 and counts.min()>=0
    np.save(sub/f'stream/counts_{name}.npy',counts.astype(np.uint8))
    t=int((counts*lens).sum()); tot+=t
    print(name,'docs',len(counts),'unique',int(np.count_nonzero(counts)),'max',int(counts.max()),'tokens',t)
print('described tokens',tot,'stream tokens',stream.get('stream_tokens'), {k:(v if not isinstance(v,(list,dict)) else '...') for k,v in stream.items()})
EOF
ls -la /app/submission /app/submission/stream
