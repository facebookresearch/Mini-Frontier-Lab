python3 - <<'EOF'
from pathlib import Path
p = Path('run_endgame.sh'); s = p.read_text()
old = 'TRAINER_PATTERN=${EG_TRAINER_PATTERN:-code/train.py}\n'
new = 'TRAINER_PATTERN=${EG_TRAINER_PATTERN:-code/train.py}\nWATCH_PATTERN=${EG_WATCH_PATTERN:-bank_convert.py watch}\n'
assert s.count(old) == 1; s = s.replace(old, new)
old = 'pkill -f "bank_convert.py watch"; sleep 0.5'
new = 'pkill -f "$WATCH_PATTERN"; sleep 0.5'
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)
EOF
bash -n run_endgame.sh && cat > /tmp/egtest/mk_chain.py <<'EOF'
"""Fixtures for a dry run of the whole end-of-run chain (driver -> base publish -> search -> finalize) on a tiny model."""
import json, os, shutil, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch
root = Path('/tmp/egtest')
# texts for the tiny D_S / D_E panels (same documents as mk_fixtures.py chose)
for name in ('D_S', 'D_E'):
    d = Path('/data/pools/final/dev') / name
    o = np.load(d / 'offsets.npy'); l = np.diff(o)
    ids = np.sort(np.r_[np.flatnonzero(l <= 300)[:24], np.flatnonzero(l > 700)[:2]])
    t = pq.read_table(d / 'text.parquet', columns=['id', 'text']).take(pa.array(ids))
    pq.write_table(t, root / 'panels' / name / 'text.parquet')
    pan_o = np.load(root / 'panels' / name / 'offsets.npy')
    assert len(pan_o) - 1 == len(ids) and np.array_equal(np.diff(pan_o), l[ids])
cfg = json.load(open(root / 'config.json'))
main = root / 'main'; arch = root / 'archive'
for d in (main, arch, root / 'bank2', root / 'work2'):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
for key in ['ema_100', 'ema_200', 'ema_300', 'ema_400', 'ema_500']:
    ck = torch.load(root / 'bank' / f'{key}.pt', weights_only=True)
    torch.save({'config': cfg, 'step': int(key.split('_')[1]), 'tokens': 0, 'n_steps': 600,
                'state_dict': {k: v.float() for k, v in ck['state_dict'].items()}}, arch / f'{key}.pt')
ck = torch.load(root / 'bank' / 'A.pt', weights_only=True)
sd = {k: (v if ('wte' in k or 'value_embeds' in k or 'pair_table' in k) else v.float()) for k, v in ck['state_dict'].items()}
torch.save({'config': cfg, 'state_dict': sd, 'step': 600, 'tokens': 19084083200, 'args': {},
            'ema': {'beta': .997, 'start_frac': .45, 'updates': 10}}, main / 'model_ema_pending.pt')
(main / 'config.json').write_text(json.dumps(cfg, indent=1))
(main / 'flop_log.jsonl').write_text(json.dumps({'step': 36380, 'tokens': 19073597440, 'flops': 1, 't': 1.0}) + '\n'
                                    + json.dumps({'step': 36400, 'tokens': 19084083200, 'flops': 2, 't': 2.0}) + '\n')
for f in ('train_log.jsonl', 'eval.jsonl', 'train.out', 'launch.sh'):
    (main / f).write_text('fixture\n')
(main / 'UNTRAINED_TAIL.json').write_text('{}')
(main / 'code').mkdir()
(main / 'code' / 'train.py').write_text('# fixture\n')
(main / 'stream').mkdir()
(main / 'stream' / 'recipe.json').write_text('{}')
# a submission-like directory
sub = root / 'sub'
if sub.exists():
    shutil.rmtree(sub)
sub.mkdir()
src = Path('/app/submission')
for f in ('model.py', 'gpt_model.py', 'flash_attention.py', 'forecast.json'):
    shutil.copy2(src / f, sub / f)
shutil.copytree(src / 'tokenizer', sub / 'tokenizer')
shutil.copytree(src / 'stream', sub / 'stream')
os.symlink(src / 'fa3', sub / 'fa3')
print('fixtures ready')
EOF
python3 /tmp/egtest/mk_chain.py && ls /tmp/egtest/main /tmp/egtest/archive /tmp/egtest/sub
