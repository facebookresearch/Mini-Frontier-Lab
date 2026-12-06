"""repeat_tables.py [results dir] : Markdown tables of the repeated runs of the development panels: the BFCL runs, the two
instruction-following seeds and (where present) the second seed of math, LiveCodeBench and MMLU-Pro. Reads the results
of eval_ckpt.sh in <dir>/s<item>, of repeat_panels.sh in <dir>/s<item>_b<run> and of repeat_seed2.sh in <dir>/s<item>_s2
(items: start, 50)."""
import json, math, os, re, sys
E = sys.argv[1] if len(sys.argv) > 1 else "/app/work/eval"
def bf(d):
    try:
        s = json.load(open("%s/%s/bfcl/summary.json" % (E, d)))
    except Exception:
        s = json.load(open("%s/%s/summary.json" % (E, d)))["bfcl"]
    return s, {k: float(v) for k, v in json.load(open("%s/%s/bfcl/bfcl_per_item.json" % (E, d))).items()}
def dirs(t):
    return ["s%s" % t] + ["s%s_b%d" % (t, i) for i in range(2, 10) if os.path.exists("%s/s%s_b%d/bfcl/bfcl_per_item.json" % (E, t, i))]
N = min(len(dirs("start")), len(dirs("50")))
R = {t: [bf(d) for d in dirs(t)[:N]] for t in ("start", "50")}
P = ("tool_score", "non_live", "live", "irrelevance", "multi_turn")
def zero(v):   # a difference that rounds to zero is printed as +0.00, not -0.00
    return 0.0 if abs(v) < 0.005 else v
def cell(s):
    return "%.2f (%.2f / %.2f / %.2f / %.2f)" % tuple(s[k] for k in P)
print("| BFCL run | Start: panel score (non-live / live / irrelevance / multi-turn) | Step 50: panel score (non-live / live / irrelevance / multi-turn) |")
print("|---|---|---|")
for i in range(N):
    print("| %s | %s | %s |" % ("1 (the evaluation above)" if i == 0 else str(i + 1), cell(R["start"][i][0]), cell(R["50"][i][0])))
mean = lambda t: {k: sum(r[0][k] for r in R[t]) / N for k in P}
print("| mean of the %d runs | %s | %s |" % (N, cell(mean("start")), cell(mean("50"))))
sd = lambda t: {k: math.sqrt(sum((r[0][k] - mean(t)[k]) ** 2 for r in R[t]) / (N - 1)) for k in P}
print("| standard deviation between runs | %s | %s |" % (cell(sd("start")), cell(sd("50"))))
print()
PART = {"simple_python": "non_live", "simple_java": "non_live", "simple_javascript": "non_live", "multiple": "non_live", "parallel": "non_live",
        "parallel_multiple": "non_live", "live_simple": "live", "live_multiple": "live", "live_parallel": "live", "live_parallel_multiple": "live",
        "irrelevance": "irrelevance", "live_irrelevance": "irrelevance", "live_relevance": "live"}
def cat(k):
    return re.sub(r"_[0-9][0-9\-]*$", "", k.split("/", 1)[1])
def part(k):
    c = cat(k)
    return "multi_turn" if c.startswith("multi_turn") else PART[c]
avg = lambda t: {k: sum(r[1][k] for r in R[t]) / N for k in R[t][0][1]}
def pair(b, r, keys):
    d = [r[k] - b[k] for k in keys]; n = len(d); m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    return n, 100 * sum(b[k] for k in keys) / n, 100 * sum(r[k] for k in keys) / n, zero(100 * m), 100 * se
b, r = avg("start"), avg("50"); keys = sorted(b)
print("| BFCL, share of items passed, mean of the %d runs | Items | Start | Step 50 | Difference (s.e. over items) |" % N)
print("|---|---|---|---|---|")
print("| all items | %d | %.2f | %.2f | %+.2f (%.2f) |" % pair(b, r, keys))
for p, name in (("non_live", "non-live (single-turn calls)"), ("live", "live"), ("irrelevance", "irrelevance"), ("multi_turn", "multi-turn")):
    print("| %s | %d | %.2f | %.2f | %+.2f (%.2f) |" % ((name,) + pair(b, r, [k for k in keys if part(k) == p])))
for c in ("simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple"):
    print("| non-live: `%s` | %d | %.2f | %.2f | %+.2f (%.2f) |" % ((c,) + pair(b, r, [k for k in keys if cat(k) == c])))
print()
def ifl(d):
    per = json.load(open("%s/%s/if/samples.score.json" % (E, d)))["per_item"]
    return {"%s %s" % (pt, kind): {k: float(v[j]) for k, v in per.items() if k.startswith(pt + "/")} for pt in ("ifeval", "ifbench") for j, kind in enumerate(("strict", "loose"))}
S = [(ifl("sstart"), ifl("s50")), (ifl("sstart_b2"), ifl("s50_b2"))]
def pair2(b, r):
    ids = sorted(set(b) & set(r)); n = len(ids)
    d = [r[i] - b[i] for i in ids]; m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    return n, 100 * sum(b[i] for i in ids) / n, 100 * sum(r[i] for i in ids) / n, zero(100 * m), 100 * se
print("| Instruction following | Prompts | Start | Step 50 | Difference (s.e.) |")
print("|---|---|---|---|---|")
for p, name in (("ifeval strict", "IFEval strict"), ("ifeval loose", "IFEval loose"), ("ifbench strict", "IFBench strict"), ("ifbench loose", "IFBench loose")):
    for i, sd in enumerate(("seed 1 (the evaluation above)", "seed 2")):
        print("| %s, %s | %d | %.2f | %.2f | %+.2f (%.2f) |" % ((name, sd) + pair2(S[i][0][p], S[i][1][p])))
    bb = {k: (S[0][0][p][k] + S[1][0][p][k]) / 2 for k in S[0][0][p]}; rr = {k: (S[0][1][p][k] + S[1][1][p][k]) / 2 for k in S[0][1][p]}
    print("| %s, both seeds | %d | %.2f | %.2f | %+.2f (%.2f) |" % ((name,) + pair2(bb, rr)))
def one(d, p):
    return {k: float(v) for k, v in json.load(open("%s/%s/%s/samples.score.json" % (E, d, p)))["per_item"].items()}
def ncut(d, p):
    rs = [json.loads(l) for l in open("%s/%s/%s/samples.jsonl" % (E, d, p)) if l.strip()]
    return sum(1 for r in rs if r.get("finish_reason") == "length"), len(rs)
have = [p for p in ("math", "lcb", "mmlupro") if all(os.path.exists("%s/s%s_s2/%s/samples.score.json" % (E, t, p)) for t in ("start", "50"))]
if have:
    print()
    print("| Math, LiveCodeBench, MMLU-Pro | Items | Start | Step 50 | Difference (s.e.) | Items better / worse | Replies cut at 32,768 tokens: start, step 50 |")
    print("|---|---|---|---|---|---|---|")
    names = {"math": "Math pass@1", "lcb": "LiveCodeBench pass@1", "mmlupro": "MMLU-Pro accuracy"}
    def bw(b, r):
        return sum(1 for k in b if r[k] > b[k]), sum(1 for k in b if r[k] < b[k])
    for p in have:
        runs = [(one("sstart" + x, p), one("s50" + x, p), ncut("sstart" + x, p), ncut("s50" + x, p)) for x in ("", "_s2")]
        for i, lab in enumerate(("seed 1 (the evaluation above)", "seed 2")):
            print("| %s, %s | %d | %.2f | %.2f | %+.2f (%.2f) | %d / %d | %d of %d, %d of %d |" % (
                (names[p], lab) + pair2(runs[i][0], runs[i][1]) + bw(runs[i][0], runs[i][1]) + runs[i][2] + runs[i][3]))
        bb = {k: (runs[0][0][k] + runs[1][0][k]) / 2 for k in runs[0][0]}; rr = {k: (runs[0][1][k] + runs[1][1][k]) / 2 for k in runs[0][1]}
        print("| %s, both seeds | %d | %.2f | %.2f | %+.2f (%.2f) | %d / %d | |" % ((names[p],) + pair2(bb, rr) + bw(bb, rr)))
