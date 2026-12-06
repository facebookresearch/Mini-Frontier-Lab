#!/usr/bin/env python3
"""Start stock vLLM servers for a native folder on the given GPUs and keep them up until this process gets SIGTERM.
usage: serve.py <model> <log dir> <gpus csv> <port0> <max_len> <max_seqs> [util=0.92]
Writes <log dir>/PIDS.json (this pid + server process groups) and <log dir>/READY when all are healthy."""
import json, os, signal, sys, time
sys.path.insert(0, '/workspace/bin')
from pathlib import Path
import subprocess, urllib.request
model, logdir, gpus, port0, max_len, max_seqs = sys.argv[1], Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
util = float(sys.argv[7]) if len(sys.argv) > 7 else 0.92
logdir.mkdir(parents=True, exist_ok=True)
for name in ('READY', 'PIDS.json'):
    if (logdir / name).exists(): (logdir / name).unlink()
procs = []
for i, gpu in enumerate(gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0')
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', model, '--served-model-name', 'm',
           '--port', str(port0 + i), '--host', '127.0.0.1', '--max-model-len', str(max_len),
           '--tensor-parallel-size', '1', '--gpu-memory-utilization', str(util), '--seed', '0',
           '--max-num-seqs', str(max_seqs), '--no-enable-prefix-caching', '--generation-config', 'vllm']
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(logdir / f'vllm_{i}.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True))
    time.sleep(2)
json.dump({'pid': os.getpid(), 'groups': [p.pid for p in procs]}, open(logdir / 'PIDS.json', 'w'))
def stop(*_):
    for p in procs:
        try: os.killpg(p.pid, 15)
        except Exception: pass
    time.sleep(3)
    for p in procs:
        try: os.killpg(p.pid, 9)
        except Exception: pass
    sys.exit(0)
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
deadline = time.time() + 1500
for i, p in enumerate(procs):
    while True:
        if p.poll() is not None:
            print(f'server {i} exited with {p.returncode}', flush=True); stop()
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port0 + i}/health', timeout=5); break
        except OSError:
            if time.time() > deadline: print('not healthy', flush=True); stop()
            time.sleep(3)
(logdir / 'READY').write_text(str(time.time()))
print('READY', flush=True)
while True: time.sleep(5)
