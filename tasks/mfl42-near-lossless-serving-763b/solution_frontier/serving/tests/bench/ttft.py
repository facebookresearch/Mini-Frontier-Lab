import json, sys, time, random, urllib.request
URL = "http://127.0.0.1:8000"
n = int(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
rng = random.Random(int(time.time()))
for r in range(reps):
    prompt = [0] + [rng.randrange(1000, 120000) for _ in range(n - 1)]
    body = {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "prompt": prompt, "max_tokens": 1, "temperature": 1.0}
    t = time.time()
    req = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=600).read()
    dt = time.time() - t
    print(f"prompt {n}: {dt:.3f}s  {n/dt:.0f} tok/s", flush=True)
