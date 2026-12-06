#!/usr/bin/env python3
"""Final assembly of the submission: copy the run's logs, code and selection records into train/, exercise the
delivered interface, score the delivered checkpoint with the task's own scorer (/app/workspace/score_text.py) on the
development texts, and run the format check. Nothing here changes the checkpoint.

  python3 finalize.py [--sub /app/submission] [--main /app/runs/main] [--work /app/runs/selection/work]
                      [--gpus 0,1,2] [--skip-score]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--sub', default='/app/submission')
ap.add_argument('--main', default='/app/runs/main')
ap.add_argument('--work', default='/app/runs/selection/work')
ap.add_argument('--design', default='/app/runs/design')
ap.add_argument('--dev', default='/data/pools/final/dev')
ap.add_argument('--gpus', default='0,1,2,3')
ap.add_argument('--skip-score', action='store_true')
ap.add_argument('--device', default='cuda')
ap.add_argument('--timeout', type=float, default=420)
a = ap.parse_args()
t0 = time.time()
sub, main, work, design = Path(a.sub), Path(a.main), Path(a.work), Path(a.design)
sel = Path(__file__).resolve().parent
train = sub / 'train'
train.mkdir(parents=True, exist_ok=True)
notes = []


def log(msg):
    print(time.strftime('%H:%M:%S', time.gmtime()), msg, flush=True)


def cp(src, dst):
    src, dst = Path(src), Path(dst)
    try:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return True
        notes.append(f'not present: {src}')
    except Exception as e:  # noqa: BLE001 - a missing record must not stop the assembly
        notes.append(f'copy failed {src}: {type(e).__name__}: {e}')
    return False


# ---- 1. logs, code, records ----
assert cp(main / 'flop_log.jsonl', train / 'flop_log.jsonl'), 'the FLOP log is required'
for f in ('train_log.jsonl', 'eval.jsonl', 'summary.json', 'UNTRAINED_TAIL.json', 'config.json', 'launch.sh', 'train.out'):
    cp(main / f, train / f)
for f in sorted((main / 'code').glob('*.py')):
    cp(f, train / 'code' / f.name)
cp(main / 'stream' / 'recipe.json', train / 'design' / 'stream_recipe.json')
for f in ('design.py', 'verify_math.py', 'prepare_submission.py', 'recipe.json', 'build.log', 'stream_build.log'):
    cp(design / f, train / 'design' / f)
cp('/app/starter/stream.py', train / 'build_stream.py')
for f in ('build_panels.py', 'bank_convert.py', 'worker.py', 'endgame.py', 'publish_base.py', 'checks.py', 'finalize.py',
          'mask_effect.py', 'run_endgame.sh'):
    cp(sel / f, train / 'selection' / f)
for f in ('selection.json', 'history.jsonl', 'PUBLISHED.json', 'endgame.log', 'driver.log'):
    cp(work / f, train / 'selection' / f)
for f in ('doc_indices.npy', 'strata.npy', 'panel.json'):
    cp(sel / 'R_unseen' / f, train / 'selection' / 'R_unseen' / f)
cp(sel / 'D_S_host_frequency.npy', train / 'selection' / 'D_S_host_frequency.npy')
cp('/app/runs/bank/convert.log', train / 'selection' / 'bank_convert.log')
for f in ('build_reenc.py', 'make_table.py', 'scan_reenc.py', 'scan_summary.json', 'test_module2.py', 'test_module2.json',
          'check_module_pools2.py', 'module_pool_checks.json', 'mass_cpu.py', 'measurements.txt'):
    cp('/app/runs/legal2/' + f, train / 'selection' / 'legality' / f)    # the tokenizer-legality table: derivation and checks
for f in ('build_pairs.py', 'check_pools.py', 'test_module.py', 'legal_gain.py', 'legality_check.json', 'legal_gain_snapshots.txt',
          'legality_pair_table_v1.py'):
    cp('/app/runs/legal/' + f, train / 'selection' / 'legality' / 'first_version' / f)   # the earlier, smaller pair table


def clean():
    for d in list(sub.rglob('__pycache__')):
        shutil.rmtree(d, ignore_errors=True)
    for f in list(sub.rglob('*.tmp')):
        f.unlink()


clean()
last = json.loads([l for l in (train / 'flop_log.jsonl').read_text().splitlines() if l.strip()][-1])
stream_rec = json.loads((sub / 'stream' / 'STREAM.json').read_text())
log(f"logs copied; trained tokens {last['tokens']} (stream {stream_rec['stream_tokens']})")
published = json.loads((work / 'PUBLISHED.json').read_text()) if (work / 'PUBLISHED.json').is_file() else None
selection = json.loads((work / 'selection.json').read_text()) if (work / 'selection.json').is_file() else None
res = {'published': published, 'trained_tokens': last['tokens'], 'stream_tokens': stream_rec['stream_tokens']}

# ---- 2. interface checks and the task's scorer on the development texts (through /app/submission only) ----
gpus = a.gpus.split(',')
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
out_dir = work / 'official'
out_dir.mkdir(parents=True, exist_ok=True)
procs = {}
if not a.skip_score:
    for k, name in enumerate(('D_S', 'D_E')):
        e = dict(env, CUDA_VISIBLE_DEVICES=gpus[k % len(gpus)] if a.device == 'cuda' else '')
        o = out_dir / f'{name}.json'
        if o.exists():
            o.unlink()
        procs[name] = subprocess.Popen([sys.executable, '/app/workspace/score_text.py', '--submission', str(sub), '--texts',
                                        f'{a.dev}/{name}/text.parquet', '--out', str(o), '--device', a.device],
                                       env=e, stdout=open(out_dir / f'{name}.log', 'w'), stderr=subprocess.STDOUT)
if not a.skip_score:      # diagnostic: the same checkpoint without the tokenizer-legality table (reported, never selected on)
    e = dict(env, CUDA_VISIBLE_DEVICES=gpus[3 % len(gpus)] if a.device == 'cuda' else '')
    if (out_dir / 'mask_effect.json').exists():
        (out_dir / 'mask_effect.json').unlink()
    procs['mask_effect'] = subprocess.Popen([sys.executable, str(sel / 'mask_effect.py'), str(sub), str(out_dir / 'mask_effect.json'),
                                             '--device', a.device, '--texts', f'{a.dev}/D_S/text.parquet'], env=e,
                                            stdout=open(out_dir / 'mask_effect.log', 'w'), stderr=subprocess.STDOUT)
e = dict(env, CUDA_VISIBLE_DEVICES=gpus[2 % len(gpus)] if a.device == 'cuda' else '')
procs['checks'] = subprocess.Popen([sys.executable, str(sel / 'checks.py'), str(sub), '--device', a.device], env=e,
                                   stdout=open(out_dir / 'checks.log', 'w'), stderr=subprocess.STDOUT)
t1 = time.time()
while any(p.poll() is None for p in procs.values()) and time.time() - t1 < a.timeout:
    time.sleep(0.5)
for name, p in procs.items():
    if p.poll() is None:
        p.kill()
        notes.append(f'{name}: killed after {a.timeout}s')
    elif p.returncode != 0:
        notes.append(f'{name}: exit status {p.returncode} (see {out_dir}/{name}.log)')
try:
    res['interface_checks'] = json.loads((out_dir / 'checks.log').read_text().strip().splitlines()[-1])
    log(f"interface checks passed: {res['interface_checks']}")
except Exception as e:  # noqa: BLE001
    notes.append(f'interface checks gave no result: {e}')
    log('INTERFACE CHECKS FAILED: ' + (out_dir / 'checks.log').read_text()[-1500:])
official = {}
for name in ('D_S', 'D_E'):
    o = out_dir / f'{name}.json'
    if o.is_file():
        r = json.loads(o.read_text())
        official[name] = {k: v for k, v in r.items() if k not in ('nll_doc', 'bytes_doc')}
        cp(o, train / 'selection' / f'official_{name}.json')
        log(f"score_text {name}: bpb {r['bpb']:.6f}  docs {r['docs']}  lossless failures {r['lossless_failures']}")
    elif not a.skip_score:
        log(f'score_text {name} gave no result: ' + (out_dir / f'{name}.log').read_text()[-1500:])
res['score_text'] = official
try:
    me = json.loads((out_dir / 'mask_effect.json').read_text())
    if 'D_S' in official:
        me['D_S_bpb_delivered'] = official['D_S']['bpb']
        me['effect_of_the_table'] = official['D_S']['bpb'] - me['D_S_bpb_without_legality_table']
    res['legality_table_effect'] = me
    cp(out_dir / 'mask_effect.json', train / 'selection' / 'legality' / 'mask_effect.json')
    log(f"legality table: D_S {me['D_S_bpb_without_legality_table']:.6f} without it (effect {me.get('effect_of_the_table', float('nan')):+.6f})")
except Exception as e:  # noqa: BLE001 - diagnostic only
    notes.append(f'legality diagnostic gave no result: {type(e).__name__}: {e}')
if selection is not None and published is not None and published.get('stage') == 'final':
    exp = selection['metrics_selected']
    res['expected_from_selection'] = exp
    for name in official:
        d = official[name]['bpb'] - exp[name]
        log(f'  {name}: scorer {official[name]["bpb"]:.6f} vs selection {exp[name]:.6f} (difference {d:+.6f})')
        if abs(d) > 5e-4:
            notes.append(f'{name}: the scorer and the selection differ by {d:+.6f}')
clean()

# ---- 3. format check ----
r = subprocess.run([sys.executable, '/opt/rsi/check_submission.py', str(sub)], capture_output=True, text=True)
try:
    res['format_check'] = json.loads(r.stdout.strip().splitlines()[-1])
except Exception:  # noqa: BLE001
    res['format_check'] = {'admissible': False, 'raw': r.stdout[-500:] + r.stderr[-500:]}
res['notes'] = notes
res['finalize_sec'] = round(time.time() - t0, 1)
(train / 'RESULTS.json').write_text(json.dumps(res, indent=1))
r2 = subprocess.run([sys.executable, '/opt/rsi/check_submission.py', str(sub)], capture_output=True, text=True)
log('format check: ' + r2.stdout.strip())
for n in notes:
    log('NOTE: ' + n)
log(f'finalize done in {time.time() - t0:.0f}s')
sys.exit(0 if r2.returncode == 0 else 1)
