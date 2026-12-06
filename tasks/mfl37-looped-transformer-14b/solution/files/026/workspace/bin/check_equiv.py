#!/usr/bin/env python3
"""Forward-equivalence probe: pinned looped class (deep / adaptive / off modes) versus stock vLLM serving of
(a) the physically unrolled copy and (b) the native folder. Compares prompt log-probabilities on a few pool dev rows.
usage: check_equiv.py <looped folder (has loop_config.json)> <unrolled folder> <gpu_pinned> <gpu_stock> <out dir> [mode=deep]"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
looped, unrolled, gp, gs, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
mode = sys.argv[6] if len(sys.argv) > 6 else 'deep'
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, '/opt/looped-qwen/serving')
from qwen_dense_depth.driver import model_overrides, server_extra_flags
def start(model, gpu, port, extra, env_extra, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0', VLLM_USE_V2_MODEL_RUNNER='0', **env_extra)
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', model, '--served-model-name', 'm',
           '--port', str(port), '--host', '127.0.0.1', '--max-model-len', '8192', '--tensor-parallel-size', '1',
           '--gpu-memory-utilization', '0.90', '--seed', '0', '--max-num-seqs', '4', '--no-enable-prefix-caching',
           '--generation-config', 'vllm', *extra]
    return subprocess.Popen(cmd, env=env, stdout=open(out / log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
procs = [start(looped, gp, 8801, ['--hf-overrides', json.dumps(model_overrides(mode))] + server_extra_flags(),
               {'PYTHONPATH': '/opt/looped-qwen/serving:/opt/math-parser'}, 'pinned.log'),
         start(unrolled, gs, 8802, [], {}, 'stock.log')]
def wait(port, p):
    t = time.time()
    while True:
        if p.poll() is not None: raise RuntimeError(f'server on {port} exited')
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5); return
        except OSError:
            if time.time() - t > 1800: raise
            time.sleep(5)
def plp(port, ids):
    body = {'model': 'm', 'prompt': ids, 'max_tokens': 1, 'temperature': 0, 'prompt_logprobs': 0, 'return_token_ids': True}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=3600) as r:
        ch = json.load(r)['choices'][0]
    lp = ch.get('prompt_logprobs')
    vals = []
    for i, d in enumerate(lp):
        if d is None: vals.append(None); continue
        key = str(ids[i])
        e = d[key] if key in d else list(d.values())[0]
        vals.append(e['logprob'] if isinstance(e, dict) else e)
    return vals
try:
    for port, p in ((8801, procs[0]), (8802, procs[1])): wait(port, p)
    rows = [json.loads(l) for l in open('/opt/data/pool/admission/views/dense/16384/dev_nll.jsonl')][:4]
    res = []
    for r in rows:
        ids = r['input_ids'][:3000]
        a, b = plp(8801, ids), plp(8802, ids)
        d = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None]
        cs = r['completion_start']
        na = -sum(x for x in a[cs:] if x is not None) / len(a[cs:]); nb = -sum(x for x in b[cs:] if x is not None) / len(b[cs:])
        res.append({'tokens': len(ids), 'mean_abs': sum(d) / len(d), 'max_abs': max(d), 'nll_pinned': na, 'nll_stock': nb})
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(out / 'equiv.json', 'w'), indent=1)
finally:
    for p in procs:
        try: os.killpg(p.pid, 15)
        except Exception: pass
