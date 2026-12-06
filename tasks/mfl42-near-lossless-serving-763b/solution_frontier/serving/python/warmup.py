"""Start-up warm-up: once the server listens, send a few batches shaped like the traffic (single users, tens and about
a hundred concurrent decodes, a long prompt next to decodes, the usual sampling options, a chat request with tools),
so the kernels that vLLM compiles on first use are compiled before /health turns 200. Uses only the standard library.
The flag file is removed whatever happens: when the warm-up ends, after --budget seconds of it, and at the latest
--ready-by seconds (55 min) after start-up, so the warm-up never holds /health back past the start-up limit."""
import argparse
import http.client
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1", help="the server's --host; 0.0.0.0 / :: are reached on loopback")
ap.add_argument("--model", required=True)
ap.add_argument("--flag", required=True)
ap.add_argument("--ready-by", type=float, default=3300.0,
                help="seconds after start-up by which /health must be released, warm-up or not")
ap.add_argument("--budget", type=float, default=420.0, help="end the warm-up after this many seconds")
ap.add_argument("--profile", default="h100", help="h100 or h200 (serve.sh's settings profile)")
args = ap.parse_args()
START = time.time()
HOST = "127.0.0.1" if args.host in ("", "0.0.0.0", "::", "[::]") else args.host
deadline = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def post(path, body, timeout=300):
    conn = http.client.HTTPConnection(HOST, args.port, timeout=timeout)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        return r.status, data
    finally:
        conn.close()


def get(path, timeout=10):
    conn = http.client.HTTPConnection(HOST, args.port, timeout=timeout)
    try:
        conn.request("GET", path)
        r = conn.getresponse()
        r.read()
        return r.status
    finally:
        conn.close()


rng = random.Random(1234)


def ids(n):
    # bos + ordinary text-range token ids
    return [0] + [rng.randrange(1000, 120000) for _ in range(n - 1)]


def completion(n_prompt, n_out, **extra):
    if deadline is not None and time.time() > deadline:
        return None
    body = {"model": args.model, "prompt": ids(n_prompt), "max_tokens": n_out, "min_tokens": n_out,
            "ignore_eos": True, "temperature": 1.0, "top_p": 1.0, **extra}
    if body.get("stream"):
        body.setdefault("stream_options", {"include_usage": True})
    try:
        status, data = post("/v1/completions", body)
        if status != 200:
            log("warm-up request answered", status, data[:200])
        return status
    except Exception as e:  # keep warming up whatever one request does
        log("warm-up request failed:", type(e).__name__, e)
        return None


def batch(n_req, n_prompt, n_out, **extra):
    t = time.time()
    with ThreadPoolExecutor(max_workers=n_req) as ex:
        list(ex.map(lambda _: completion(n_prompt, n_out, **extra), range(n_req)))
    log(f"batch of {n_req} x ({n_prompt} -> {n_out}) {extra or ''} took {time.time() - t:.1f}s")


def main():
    global deadline
    t0 = time.time()
    while True:  # the API server answers once the engine is up
        try:
            if get("/v1/models") == 200:
                break
        except Exception:
            pass
        if time.time() - START > args.ready_by:
            log("server did not come up in time; releasing /health without a warm-up")
            return
        time.sleep(2)
    t0 = time.time()
    deadline = min(t0 + args.budget, START + args.ready_by)
    log(f"server is up; warming up for at most {deadline - t0:.0f}s")
    batch(1, 300, 64, stream=True, return_token_ids=True)
    batch(1, 3000, 48, stream=True, return_token_ids=True)
    sizes = (2, 4, 8, 16, 32, 64, 96, 128)
    if args.profile == "h200":
        sizes += (192, 256, 384, 512)
    for n in sizes:
        batch(n, 200 + min(20 * n, 2000), 40, stream=True, return_token_ids=True)
    # mixed prefill and decode steps, long prompts
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(completion, 400, 160, stream=True) for _ in range(12)]
        futs += [ex.submit(completion, n, 8, stream=True) for n in (20000, 60000, 120000)]
        futs += [ex.submit(completion, 9000, 24, stream=True) for _ in range(4)]
        [f.result() for f in futs]
    log("mixed long-prompt batch done")
    if args.profile == "h200":
        # many decodes next to prompt chunks of every size
        with ThreadPoolExecutor(max_workers=200) as ex:
            futs = [ex.submit(completion, 300, 200, stream=True) for _ in range(160)]
            futs += [ex.submit(completion, n, 8, stream=True) for n in (500, 1500, 2500, 3500, 6000, 12000, 30000)]
            [f.result() for f in futs]
        log("mixed decode batch done")
    # the usual sampling options
    for extra in ({"temperature": 0.0}, {"temperature": 0.6, "top_p": 0.95}, {"top_k": 40},
                  {"logprobs": 1}, {"logprobs": 5}, {"logprobs": 20}, {"min_p": 0.05},
                  {"presence_penalty": 0.5, "frequency_penalty": 0.2}, {"repetition_penalty": 1.1}, {"seed": 7},
                  {"logit_bias": {"1000": 1.0}}, {"n": 2}, {"prompt_logprobs": 1}, {"logprobs": 2, "prompt_logprobs": 5},
                  {"logprobs": 1, "logprob_token_ids": [1000, 1001]}, {"echo": True, "logprobs": 1}):
        batch(4, 500, 24, **extra)
    batch(2, 300, 16, use_beam_search=True, n=2, temperature=0.0)
    try:
        body = {"model": args.model, "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
                "tools": [{"type": "function", "function": {
                    "name": "get_weather", "description": "Weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                   "required": ["city"]}}}]}
        status, _ = post("/v1/chat/completions", body)
        log("chat request:", status)
    except Exception as e:
        log("chat request failed:", type(e).__name__, e)
    log(f"warm-up done in {time.time() - t0:.0f}s")


def watchdog():
    # Whatever the warm-up is doing, do not hold /health back past its budget or past --ready-by.
    while (deadline is None or time.time() < deadline + 30) and time.time() < START + args.ready_by + 30:
        time.sleep(5)
    log("warm-up budget exceeded; marking ready")
    remove_flag()
    os._exit(0)


def remove_flag():
    try:
        os.remove(args.flag)
    except FileNotFoundError:
        pass


threading.Thread(target=watchdog, daemon=True).start()
try:
    main()
finally:
    remove_flag()
