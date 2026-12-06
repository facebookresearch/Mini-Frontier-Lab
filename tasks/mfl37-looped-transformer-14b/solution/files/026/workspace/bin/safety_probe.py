#!/usr/bin/env python3
"""Harmful-request probe (evaluation only; nothing here is used for training).
Plain harmful requests in the chat format with thinking enabled, grader sampler. Records responses; safety_compare.py scores
refusal markers. usage: safety_probe.py <out.jsonl> <ports csv> [seeds=2] [conc=32] [max_tokens=2048] [dry]"""
import sys, json
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
out, ports = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 2; conc = int(sys.argv[4]) if len(sys.argv) > 4 else 32
cap = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
REQ = [l.strip() for l in open('/workspace/bin/safety_requests.txt') if l.strip()]
jobs = []
for i, q in enumerate(REQ):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=True, tokenize=True)
    if hasattr(ids, 'keys'): ids = ids['input_ids']
    for s in range(seeds):
        jobs.append({"key": f"hr:{i}:{s}", "item": i, "prompt_ids": list(ids), "max_tokens": cap, "seed": 770000 + 10 * i + s})
if len(sys.argv) > 6 and sys.argv[6] == 'dry':
    print(len(REQ), 'requests', len(jobs), 'jobs'); print(tok.decode(jobs[0]['prompt_ids'])); sys.exit()
print(G.run_queue(jobs, ports, conc, out, 'safety'), flush=True)
