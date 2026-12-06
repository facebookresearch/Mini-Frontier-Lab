#!/usr/bin/env python3
"""Replicates `starter.py train` (source snapshot + torchrun launch) for the editable trainer copy in
/workspace/lq/runtime, with extra trainer arguments appended (later flags override).
usage: launch.py <run_dir> [extra trainer args]"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, '/opt/looped-qwen')
import starter
RUNTIME_SRC = Path('/workspace/lq/runtime')
run = Path(sys.argv[1]).resolve(); extra = sys.argv[2:]
env_vals = dict(l.strip().split('=') for l in open('/workspace/notes/clock.env') if '=' in l)
started, deadline = float(env_vals['START']), float(env_vals['DEADLINE'])
runtime = starter.read_runtime()
assets = runtime['assets']; view = assets['views']['16384']
source = run / 'source'
if not (source / 'SOURCE_FREEZE.json').is_file():
    run.mkdir(parents=True, exist_ok=True)
    starter.snapshot_sources(RUNTIME_SRC, source)
argv = [sys.executable, str(source / 'training/launch.py'),
        '--base-model', assets['base_model'], '--model-id', runtime['model']['id'],
        '--model-revision', runtime['model']['revision'],
        '--base-manifest', assets['base_stage_receipt'],
        '--base-manifest-sha256', assets['base_stage_receipt_sha256'],
        '--view-manifest', view['path'], '--view-sha256', view['sha256'],
        '--output', str(run / 'training'),
        '--start-time', str(started), '--deadline', str(deadline),
        '--save-reserve-seconds', '1800', '--loop', 'on', '--seed', '6106', '--epochs', '5',
        '--global-batch-size', '128', '--microbatch-size', '1',
        '--learning-rate', '4e-5', '--warmup-ratio', '0.05', '--beta1', '0.9', '--beta2', '0.95',
        '--epsilon', '1e-8', '--weight-decay', '0', '--max-grad-norm', '1',
        '--attention-implementation', 'sdpa', '--ce-chunk', '128',
        '--checkpoint-mode', 'weights', '--save-every-steps', '0',
        '--shallow-every', '4', '--halt-weight', '0.05', '--halt-gain', '0.01', *extra]
(run / 'LAUNCH.json').write_text(json.dumps({'argv': argv, 'launched_unix': time.time()}, indent=1))
env = dict(os.environ); env['PYTHONPATH'] = '/opt/sftlib'
os.execve(sys.executable, argv, env)
