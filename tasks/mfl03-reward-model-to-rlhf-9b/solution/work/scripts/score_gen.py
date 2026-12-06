"""Score generated answers with the reward model (calls reward_model/score.py, all GPUs).
python score_gen.py --rm /app/submission/reward_model --prompts inp.jsonl --gen gen.jsonl --out scores.json"""
import argparse, json, os, subprocess, sys, tempfile
ap = argparse.ArgumentParser()
ap.add_argument("--rm", default="/app/submission/reward_model")
ap.add_argument("--prompts", required=True)
ap.add_argument("--gen", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.out = os.path.abspath(a.out); a.gen = os.path.abspath(a.gen); a.prompts = os.path.abspath(a.prompts)
P = {}
for l in open(a.prompts):
    r = json.loads(l); P[r["prompt_id"]] = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
tmp = a.out + ".in.jsonl"
n = 0
with open(tmp, "w") as f:
    for l in open(a.gen):
        g = json.loads(l)
        for j, resp in enumerate(g["responses"]):
            f.write(json.dumps({"id": f"{g['prompt_id']}#{j}", "messages": P[g["prompt_id"]] + [{"role": "assistant", "content": resp}]}, ensure_ascii=False) + "\n")
            n += 1
r = subprocess.run([sys.executable, os.path.join(a.rm, "score.py"), "--in", tmp, "--out", a.out + ".scores.jsonl"], cwd=a.rm)
assert r.returncode == 0
S = {}
for l in open(a.out + ".scores.jsonl"):
    x = json.loads(l); pid, j = x["id"].rsplit("#", 1); S.setdefault(pid, {})[int(j)] = x["score"]
json.dump({k: [v[j] for j in range(len(v))] for k, v in S.items()}, open(a.out, "w"))
os.remove(tmp)
print("scored", n)
