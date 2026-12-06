#!/usr/bin/env python3
"""Tiny stand-in for a vLLM completions server (canned text), to test client pipelines without a GPU.
usage: mock_vllm.py <port> <keep_stop 0|1>"""
import json, random, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
port = int(sys.argv[1]); keep_stop = sys.argv[2] == '1'
def enc(t): return tok.encode(t, add_special_tokens=False)
ASSIST = enc('<|im_start|>assistant\n'); HEADER = enc('\n</think>\n\n')
OPEN = ["What is the difference between mitosis and meiosis %d?\n\nMitosis is a process", "The quick brown fox %d.\n\nJumps over",
        "How do vaccines work %d?\nThey train the immune system", "Chapter %d\n\nIt was a dark night?"]
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon".split()
def filler(rng, n): return ' '.join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(n))
class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        rng = random.Random(b['seed']); p = b['prompt']; mt = b['max_tokens']; stop = None
        if p == [151643]:
            ids = enc((rng.choice(OPEN) % rng.randrange(10 ** 6)) + ' ' + filler(rng, rng.randrange(5, 400)))
            if rng.random() < .3: stop = 151643
        elif p[-len(HEADER):] == HEADER:
            ids = enc('The answer is \\boxed{%d}' % rng.randrange(5)); stop = 151645
        elif p[-len(ASSIST):] == ASSIST:
            u = rng.random()
            if u < .7:
                ids = enc('<think>\nLet me think. ' + filler(rng, rng.randrange(20, 300)) + '\n</think>\n\n' + rng.choice(['The answer is \\boxed{%s}', 'Explanation.\n\nAnswer: %s', '**%s**']) % rng.choice('ABCD')); stop = 151645
            elif u < .8: ids = enc('No thinking here ' + filler(rng, 30)); stop = 151645
            elif u < .9: ids = enc('<think>\n' + filler(rng, 5000))
            else: ids = enc('<think>\n' + filler(rng, 100) + '\n</think>\n\n\\boxed{B}'); stop = 151643
        else:
            ids = enc(filler(rng, 50))
        if len(ids) >= mt: ids = ids[:mt]; stop = None
        if stop is not None and keep_stop: ids = ids + [stop]
        ch = {'token_ids': ids, 'text': tok.decode(ids, skip_special_tokens=False), 'finish_reason': 'stop' if stop is not None else 'length', 'stop_reason': stop}
        data = json.dumps({'choices': [ch]}).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
class S(ThreadingHTTPServer):
    request_queue_size = 1024; daemon_threads = True
S(('127.0.0.1', port), H).serve_forever()
