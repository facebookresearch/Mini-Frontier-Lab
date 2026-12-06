mkdir -p /app/runs/bank && cd /app/runs/selection && cat > bank_convert.py <<'EOF'
"""Convert weight snapshots to BF16 copies ("the bank") that the end-game workers load onto their GPUs.

  python3 bank_convert.py watch            # loop: convert every /app/runs/ema_archive/ema_<step>.pt that appears
  python3 bank_convert.py one SRC KEY      # convert one checkpoint (e.g. /app/runs/main/model_ema.pt as key A)

CPU only. A bank file holds {"state_dict": {parameter name: BF16 tensor}, "step", "frac", "source"}.
"""
import json
import sys
import time
from pathlib import Path

import torch

ARCH = Path('/app/runs/ema_archive')
BANK = Path('/app/runs/bank')
torch.set_num_threads(8)


def convert(src, key):
    t0 = time.time()
    ck = torch.load(src, map_location='cpu', mmap=True, weights_only=True)
    sd = {k: v.to(torch.bfloat16) for k, v in ck['state_dict'].items()}
    step = int(ck.get('step', -1))
    n_steps = int(ck.get('n_steps', 0)) or None
    tmp = BANK / f'{key}.tmp'
    torch.save({'state_dict': sd, 'step': step, 'frac': (step / n_steps) if n_steps else None, 'source': str(src)}, tmp)
    tmp.replace(BANK / f'{key}.pt')
    print(json.dumps({'key': key, 'src': str(src), 'step': step, 'tensors': len(sd),
                      'params': int(sum(v.numel() for v in sd.values())), 'sec': round(time.time() - t0, 1)}), flush=True)


def main():
    BANK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'one':
        convert(Path(sys.argv[2]), sys.argv[3])
        return
    while True:
        for f in sorted(ARCH.glob('ema_*.pt'), key=lambda p: int(p.stem.split('_')[1])):
            key = f.stem
            if not (BANK / f'{key}.pt').exists():
                time.sleep(2)     # the file was renamed into place atomically; small grace period anyway
                try:
                    convert(f, key)
                except Exception as e:  # noqa: BLE001
                    print(json.dumps({'key': key, 'error': f'{type(e).__name__}: {e}'}), flush=True)
        if (BANK / 'STOP').exists():
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
EOF
nohup python3 bank_convert.py watch > /app/runs/bank/convert.log 2>&1 &
echo started $!
