import json, shutil
from pathlib import Path
import numpy as np
run=Path('/app/runs/main')
sub=Path('/app/submission')
s=(run/'code/model.py').read_text()
s=s.replace('''        if bounds is not None:
            from flash_attention import packed_attention
            y = packed_attention(q, k, v, bounds, T, window_size)
        else:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)''', '''        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)''')
s=s.replace('''        if targets is not None and self.training and loss_reduction == "mean" and self.config.softcap > 0:
            from train_xent import mean_ce
            return mean_ce(logits, targets, self.config.softcap)
''','')
(sub/'gpt_model.py').write_text(s)
sroot=run/'stream'
stream=json.loads((sroot/'STREAM.json').read_text())
shutil.copy2(sroot/'STREAM.json',sub/'stream/STREAM.json')
for name in ('E','S','R'):
    counts=None
    for i in range(len(stream['phases'])):
        a=np.load(sroot/f'manifest/{name}_phase{i}.npy',mmap_mode='r')
        if counts is None: counts=np.zeros(a.shape,np.uint16)
        counts+=a
    if name=='E':
        assert not np.any(counts[np.load('/data/pools/final/E_excluded.npy')])
        assert counts.max()==1
    assert counts.max()<256
    np.save(sub/f'stream/counts_{name}.npy',counts.astype(np.uint8))
    print(name, 'unique', int(np.count_nonzero(counts)), 'max', int(counts.max()))
for py in (run/'code').glob('*.py'): shutil.copy2(py,sub/'train/code'/py.name)
# Preserve the exact stream builder used to produce STREAM.json.
shutil.copy2('/app/starter/stream.py',sub/'train/build_stream.py')
for f in ('design.py','verify_math.py','verification.log','prepare_submission.py'):
    shutil.copy2(Path('/app/runs/design')/f,sub/'train'/f)
shutil.copy2(run/'launch.sh',sub/'train/launch.sh')
