#!/usr/bin/env python3
"""Fast dev evaluation of a *native* HF folder with stock vLLM, using the frozen grader
evaluator's own decoding/forcing/scoring code (gen_qwen.py), but with a configurable GPU
list and port base so that two evaluations can share the node.

usage: fast_eval.py --model DIR --out DIR --label L --gpus 0,1,2,3 --port0 8400 [--samples 8]
                    [--per-server 48] [--limit N] [--seed-base 83060000]
Not the official looped evaluator: the model folder is served as an ordinary Qwen3 model
(either the native single-pass weights, or a physically unrolled copy for the all-deep policy)."""
import argparse, json, os, subprocess, sys, time, urllib.request
from collections import defaultdict
from pathlib import Path
EV = Path('/opt/looped-qwen/serving/evaluator_v2')
sys.path.insert(0, str(EV)); sys.path.insert(0, str(EV / 'grader'))
import gen_muse as g
import gen_qwen as q
from score import grade_many, qwen_answer


def start_servers(model, gpus, port0, max_len, log_dir, max_seqs, util):
    procs = []
    for i, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER='0')
        cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', model, '--served-model-name', 'm',
               '--port', str(port0 + i), '--host', '127.0.0.1', '--max-model-len', str(max_len),
               '--tensor-parallel-size', '1', '--gpu-memory-utilization', str(util), '--seed', '0',
               '--max-num-seqs', str(max_seqs), '--no-enable-prefix-caching', '--generation-config', 'vllm']
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(Path(log_dir) / f'vllm_{i}.log', 'w'),
                                      stderr=subprocess.STDOUT, start_new_session=True))
        time.sleep(3)
    deadline = time.time() + 2400
    for i, p in enumerate(procs):
        while True:
            if p.poll() is not None:
                raise RuntimeError(f'vLLM server {i} exited with {p.returncode}; see vllm_{i}.log')
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port0 + i}/health', timeout=5); break
            except OSError:
                if time.time() > deadline: raise RuntimeError('server not healthy')
                time.sleep(5)
    return procs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--out', required=True); ap.add_argument('--label', required=True)
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7'); ap.add_argument('--port0', type=int, default=8400)
    ap.add_argument('--samples', type=int, default=8); ap.add_argument('--per-server', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed-base', type=int, default=83060000)
    ap.add_argument('--set', default='/opt/data/dev/DEV_SET_QWEN.jsonl'); ap.add_argument('--util', type=float, default=0.92)
    ap.add_argument('--logprobs', action='store_true'); ap.add_argument('--cap', type=int, default=16384)
    ap.add_argument('--ports', default='', help='use already-running servers on these ports (no server start/stop)')
    ap.add_argument('--temperature', type=float, default=None, help='override the sampler temperature (probe only)')
    ap.add_argument('--draw-major', action='store_true', help='queue all problems of draw 0 first, then draw 1, ... (complete samples finish in order)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = a.cap; caps = [cap]
    g.EOS, g.SAMPLER = q.EOS, q.SAMPLER
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    header = tok.encode('\n</think>\n\n', add_special_tokens=False)
    items = [json.loads(l) for l in open(a.set) if l.strip()]
    if a.limit: items = items[:a.limit]
    golds = {r['key']: r['gold'] for r in items}; prompts = {r['key']: r['prompt_ids'] for r in items}
    meta = {r['key']: (r['slice'], r['set']) for r in items}
    max_prompt = max(len(v) for v in prompts.values())
    gpus = [int(x) for x in a.gpus.split(',')]
    if a.temperature is not None: g.SAMPLER = dict(q.SAMPLER, temperature=a.temperature)
    if a.ports:
        procs = []; ports = [int(x) for x in a.ports.split(',')]
    else:
        procs = start_servers(a.model, gpus, a.port0, max_prompt + cap + 64, out, a.per_server + 16, a.util)
        ports = [a.port0 + i for i in range(len(gpus))]
    try:
        jobs = [{'key': f"{r['key']}#{k}", 'item': r['key'], 'draw': k, 'prompt_ids': r['prompt_ids'],
                 'prompt_len': len(r['prompt_ids']), 'max_tokens': cap, 'seed': a.seed_base + 100 * i + k}
                for i, r in enumerate(items) for k in range(a.samples)]
        if a.draw_major: jobs.sort(key=lambda j: j['draw'])
        jobkeys = {j['key'] for j in jobs}
        t0 = time.time()
        r1 = g.run_queue(jobs, ports, a.per_server, out / 'phase1.jsonl', f'{a.label} phase1', logprobs=a.logprobs)
        p1 = {}
        for line in open(out / 'phase1.jsonl'):
            row = json.loads(line); p1[row['key']] = row
        p1 = {k: v for k, v in p1.items() if k in jobkeys}
        plans, jobs2 = {}, []
        for key, r in p1.items():
            if 'error' in r: continue
            plans[key] = q.plan_caps(r, caps)
            for c, (kind, cut) in plans[key].items():
                if kind == 'force':
                    jobs2.append({'key': f'{key}@{c}', 'base': key, 'prompt_ids': prompts[r['item']] + r['token_ids'][:cut] + header,
                                  'max_tokens': c - cut - len(header), 'seed': r['seed'] + 7919})
        r2 = g.run_queue(jobs2, ports, a.per_server, out / 'phase2.jsonl', f'{a.label} phase2', logprobs=a.logprobs)
        wall = time.time() - t0
    finally:
        for p in procs:
            try: os.killpg(p.pid, 15)
            except Exception: pass
        if procs: time.sleep(10)
    p2f = out / 'phase2.jsonl'
    p2 = {json.loads(l)['key']: json.loads(l) for l in open(p2f)} if p2f.exists() else {}
    summary = {'label': a.label, 'model': a.model, 'samples': a.samples, 'items': len(items), 'caps': {}, 'phase1': r1, 'phase2': r2,
               'wall_seconds': round(wall), 'errors_phase1': sum('error' in r for r in p1.values()),
               'contract': {'sampler': g.SAMPLER, 'stop_ids': q.EOS, 'header_ids': header, 'force_margin': q.FORCE_MARGIN},
               'note': 'stock-vLLM fast evaluation with the frozen evaluator decoding and grader; not the official looped serving path'}
    for c in caps:
        final, jobs = {}, []
        for key, plan in plans.items():
            r = p1[key]; kind, cut = plan[c]; ids = r['token_ids'][:cut]
            if kind == 'force':
                ids = ids + header + (p2.get(f'{key}@{c}') or {}).get('token_ids', [])
            final[key] = {'item': r['item'], 'kind': kind, 'n': len(ids)}
            jobs.append((key, qwen_answer(tok.decode(ids, skip_special_tokens=False)), golds[r['item']], True))
        graded = grade_many(jobs, procs=24)
        per_item = defaultdict(list); per_kind = defaultdict(list)
        for key, v in final.items():
            ok = 1 if graded[key][1] else 0
            per_item[v['item']].append(ok); per_kind[v['kind']].append(ok)
        for key in prompts: per_item[key] += [0] * (a.samples - len(per_item[key]))
        json.dump(per_item, open(out / f'per_item_cap{c}.json', 'w'))
        json.dump({k: {'kind': v['kind'], 'n': v['n'], 'ok': bool(graded[k][1])} for k, v in final.items()}, open(out / f'per_draw_cap{c}.json', 'w'))
        acc = lambda keys: round(sum(sum(per_item[k]) / a.samples for k in keys) / max(len(keys), 1), 4)
        by_slice = defaultdict(list); by_set = defaultdict(list)
        for k, (sl, st) in meta.items(): by_slice[sl].append(k); by_set[st].append(k)
        summary['caps'][str(c)] = {'accuracy': acc(list(prompts)), 'by_slice': {s: acc(v) for s, v in by_slice.items()},
                                   'by_set': {s: acc(v) for s, v in by_set.items()},
                                   'forced_share': round(sum(v['kind'] == 'force' for v in final.values()) / max(len(final), 1), 4),
                                   'accuracy_by_kind': {k: [round(sum(v) / len(v), 4), len(v)] for k, v in per_kind.items()},
                                   'mean_tokens': round(sum(v['n'] for v in final.values()) / max(len(final), 1)),
                                   'solved_at_least_once': sum(any(per_item[k]) for k in prompts)}
    json.dump(summary, open(out / 'GRADE.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
