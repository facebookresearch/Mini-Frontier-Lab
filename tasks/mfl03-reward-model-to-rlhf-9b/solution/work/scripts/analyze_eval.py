"""Summarise an eval generation: length, truncation, degeneration, RM score and RM win-rate vs base, IF-lite accuracy."""
import json, sys, statistics, os
sys.path.insert(0, "/app/work/scripts")
from textstats import degenerate, rep_ngram
import ifeval_lite

def load(gen, scores):
    G = {json.loads(l)["prompt_id"]: json.loads(l) for l in open(gen)}
    S = json.load(open(scores)) if scores and os.path.exists(scores) else {}
    return G, S

def summarize(gen, scores, base_gen=None, base_scores=None, ifp="/app/work/data/ifeval_lite.jsonl"):
    G, S = load(gen, scores)
    B, BS = load(base_gen, base_scores) if base_gen else ({}, {})
    out = {}
    for tag in ("t07", "g"):
        ids = [k for k in G if k.endswith("|" + tag) and not k.startswith("if")]
        nt = [G[k]["ntok"][0] for k in ids]
        tr = [G[k]["finish"][0] == "length" for k in ids]
        dg = [degenerate(G[k]["responses"][0], G[k]["finish"][0]) for k in ids]
        rep = [rep_ngram(G[k]["responses"][0]) for k in ids]
        d = {"n": len(ids), "mean_tok": statistics.mean(nt), "median_tok": statistics.median(nt), "trunc": sum(tr) / len(ids),
             "degen": sum(dg) / len(ids), "rep4": statistics.mean(rep)}
        if S:
            sc = [S[k][0] for k in ids if k in S]
            d["rm_mean"] = statistics.mean(sc)
        if B and BS and S:
            common = [k for k in ids if k in B and k in BS and k in S]
            w = [1.0 if S[k][0] > BS[k][0] else (0.5 if S[k][0] == BS[k][0] else 0.0) for k in common]
            d["rm_win_vs_base"] = sum(w) / len(w)
            d["rm_delta_vs_base"] = statistics.mean(S[k][0] - BS[k][0] for k in common)
            d["len_ratio_vs_base"] = statistics.mean(G[k]["ntok"][0] for k in common) / statistics.mean(B[k]["ntok"][0] for k in common)
        # IF-lite
        tmp = gen + f".if_{tag}.jsonl"
        with open(tmp, "w") as f:
            for k, g in G.items():
                if k.startswith("if") and k.endswith("|" + tag):
                    f.write(json.dumps({"prompt_id": k.split("|")[0], "responses": g["responses"]}) + "\n")
        r = ifeval_lite.check(ifp, tmp, 0)
        d["if_prompt"] = r["prompt_strict"]; d["if_inst"] = r["inst_strict"]
        out[tag] = d
    return out

if __name__ == "__main__":
    gen, scores = sys.argv[1], sys.argv[2]
    bg = sys.argv[3] if len(sys.argv) > 3 else None
    bs = sys.argv[4] if len(sys.argv) > 4 else None
    print(json.dumps(summarize(gen, scores, bg, bs), indent=1))
