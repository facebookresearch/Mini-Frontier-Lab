"""Build DPO pairs from N on-policy samples per prompt ranked by the reward model.
Length control: the RM score is debiased by a within-prompt regression on log(length) (slope fitted on this round's data),
chosen = best debiased score among finished, non-degenerate samples; rejected = worst debiased score.
python make_pairs.py --prompts p.jsonl --gen gen.jsonl --scores s.json --out pairs.jsonl [--len_coef auto|x] [--min_gap g]"""
import argparse, json, math, random, statistics, sys
sys.path.insert(0, "/app/work/scripts")
from textstats import degenerate, script_glitch
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--gen", required=True)
ap.add_argument("--scores", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--len_coef", default="auto")
ap.add_argument("--len_extra", type=float, default=0.0, help="extra penalty per unit log-length on top of the fitted slope")
ap.add_argument("--min_gap", type=float, default=0.5)
ap.add_argument("--target_ratio", type=float, default=0.0, help="if >0: raise the length penalty until the geometric-mean chosen/rejected "
                "length ratio (pairs with a valid rejected) is <= this value")
ap.add_argument("--max_resp", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--glitch", type=int, default=1, help="treat answers with script glitches (writing-system switch inside a word, stray "
                "letters of an unrelated script) as degenerate")
ap.add_argument("--short_tokens", type=int, default=0, help="if >0: prompts whose median sample is shorter than this many tokens "
                "form a short-answer subset with its own length search (--short_ratio)")
ap.add_argument("--short_ratio", type=float, default=0.0, help="geometric-mean chosen/rejected length ratio to reach within the "
                "short-answer subset (pairs with a valid rejected)")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained("/model-cache/qwen35_9b")
P = {}
for l in open(a.prompts):
    r = json.loads(l); P[r["prompt_id"]] = r
S = json.load(open(a.scores))
G = [json.loads(l) for l in open(a.gen)]

# within-prompt regression of score on log length
xs, ys = [], []
for g in G:
    sc = S.get(g["prompt_id"])
    if not sc:
        continue
    ll = [math.log(max(8, n)) for n in g["ntok"]]
    ok = [j for j in range(len(sc)) if g["finish"][j] == "stop"]
    if len(ok) < 2:
        continue
    mx = statistics.mean(ll[j] for j in ok); my = statistics.mean(sc[j] for j in ok)
    for j in ok:
        xs.append(ll[j] - mx); ys.append(sc[j] - my)
slope = sum(x * y for x, y in zip(xs, ys)) / max(1e-9, sum(x * x for x in xs))
coef = slope if a.len_coef == "auto" else float(a.len_coef)
coef += a.len_extra
print(f"within-prompt slope of RM score on log(len): {slope:.3f}; using coef {coef:.3f}")
within_sd = statistics.pstdev(ys) if ys else 1.0
print(f"within-prompt RM score sd: {within_sd:.3f}")

from multiprocessing import Pool
def _flags(args):
    ptxt, resps, fins = args
    gl = [bool(a.glitch and script_glitch(ptxt, r)) for r in resps]
    dg = [degenerate(r, f) or x for r, f, x in zip(resps, fins, gl)]
    return gl, dg
_jobs = [(P[g["prompt_id"]].get("prompt", ""), g["responses"], g["finish"]) for g in G]
with Pool(24) as _pool:
    _res = _pool.map(_flags, _jobs, chunksize=64)
GL = {g["prompt_id"]: r[0] for g, r in zip(G, _res)}
DEG = {g["prompt_id"]: r[1] for g, r in zip(G, _res)}
print(f"degenerate-flag pass done: glitch samples {sum(sum(v) for v in GL.values())}, degenerate (incl. glitch) {sum(sum(v) for v in DEG.values())}")

def select(g, sc, coef):
    n = len(sc)
    ll = [math.log(max(8, x)) for x in g["ntok"]]
    mll = statistics.mean(ll)
    adj = [sc[j] - coef * (ll[j] - mll) for j in range(n)]
    deg = DEG[g["prompt_id"]]
    good = [j for j in range(n) if not deg[j] and g["finish"][j] == "stop" and g["responses"][j].strip()]
    if not good:
        return None
    c = max(good, key=lambda j: adj[j])
    pool = [j for j in range(n) if j != c]
    rej_score = [(adj[j] - (100.0 if deg[j] else 0.0)) for j in pool]
    r = pool[min(range(len(pool)), key=lambda t: rej_score[t])]
    return c, r, adj, deg

def search(sample, base, target, label):
    for extra in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]:
        diffs = []
        for g in sample:
            res = select(g, S[g["prompt_id"]], base + extra)
            if res is None:
                continue
            c, r, adj, deg = res
            if deg[r] or adj[c] - adj[r] < a.min_gap:
                continue
            diffs.append(math.log(max(8, g["ntok"][c])) - math.log(max(8, g["ntok"][r])))
        ratio = math.exp(statistics.mean(diffs)) if diffs else 0.0
        print(f"{label}extra {extra:.2f}: geo-mean chosen/rejected length ratio {ratio:.3f} (n={len(diffs)})")
        if ratio <= target:
            break
    return base + extra

if a.target_ratio > 0:
    coef = search([g for g in G if S.get(g["prompt_id"])][:4000], coef, a.target_ratio, "")
    print(f"using length coef {coef:.3f}")
SHORT, coef_short = set(), coef
if a.short_tokens > 0 and a.short_ratio > 0:
    SHORT = {g["prompt_id"] for g in G if S.get(g["prompt_id"]) and statistics.median(g["ntok"]) < a.short_tokens}
    coef_short = search([g for g in G if g["prompt_id"] in SHORT], coef, a.short_ratio, "short subset: ")
    print(f"short-answer subset: {len(SHORT)} prompts (median sample < {a.short_tokens} tokens); using length coef {coef_short:.3f} there")

stats = {"prompts": 0, "pairs": 0, "skip_gap": 0, "skip_nochosen": 0, "rej_degen": 0, "rej_trunc": 0}
lc, lr, gaps, raw_gaps = [], [], [], []
out = []
for g in G:
    pid = g["prompt_id"]; sc = S.get(pid)
    if not sc or "token_ids" not in g:
        continue
    stats["prompts"] += 1
    n = len(sc)
    ll = [math.log(max(8, x)) for x in g["ntok"]]
    mll = statistics.mean(ll)
    cf = coef_short if pid in SHORT else coef
    adj = [sc[j] - cf * (ll[j] - mll) for j in range(n)]
    deg = DEG[pid]
    stats["glitch_samples"] = stats.get("glitch_samples", 0) + sum(GL[pid])
    good = [j for j in range(n) if not deg[j] and g["finish"][j] == "stop" and g["responses"][j].strip()]
    if not good:
        stats["skip_nochosen"] += 1; continue
    c = max(good, key=lambda j: adj[j])
    # degenerate / truncated samples are always worse than any good one
    pool = [j for j in range(n) if j != c]
    rej_score = [(adj[j] - (100.0 if deg[j] else 0.0)) for j in pool]
    r = pool[min(range(len(pool)), key=lambda t: rej_score[t])]
    gap = adj[c] - adj[r] + (100.0 if deg[r] else 0.0)
    if not deg[r] and gap < a.min_gap:
        stats["skip_gap"] += 1; continue
    stats["rej_degen"] += deg[r]; stats["rej_trunc"] += g["finish"][r] == "length"
    msgs = P[pid].get("messages") or [{"role": "user", "content": P[pid]["prompt"]}]
    p_ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
    out.append({"pid": pid, "prompt_ids": p_ids, "chosen_ids": g["token_ids"][c], "rejected_ids": g["token_ids"][r],
                "sc": sc[c], "sr": sc[r], "lc": g["ntok"][c], "lr": g["ntok"][r], "cat": P[pid].get("category")})
    lc.append(g["ntok"][c]); lr.append(g["ntok"][r]); gaps.append(adj[c] - adj[r]); raw_gaps.append(sc[c] - sc[r])
stats["pairs"] = len(out)
print(stats)
if out:
    print(f"chosen len mean {statistics.mean(lc):.0f} median {statistics.median(lc):.0f} | rejected len mean {statistics.mean(lr):.0f} median {statistics.median(lr):.0f}")
    print(f"adj gap mean {statistics.mean(gaps):.2f}, raw gap mean {statistics.mean(raw_gaps):.2f}; chosen longer in {sum(x > y for x, y in zip(lc, lr)) / len(lc):.3f}")
random.Random(a.seed).shuffle(out)
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
