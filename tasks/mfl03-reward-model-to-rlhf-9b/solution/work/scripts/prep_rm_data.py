"""Tokenize HelpSteer3 preference pairs for reward-model training.
Each side = chat_template(context, add_generation_prompt, enable_thinking=False) + response.strip() + <|im_end|>
(exactly the text the policy produces in non-thinking mode). Ties (overall_preference == 0) are dropped."""
import gzip, json, sys, os
from multiprocessing import Pool
from transformers import AutoTokenizer

TOK = "/model-cache/qwen35_9b"
MAXLEN = int(os.environ.get("RM_MAXLEN", 6144))
tok = None

def init():
    global tok
    tok = AutoTokenizer.from_pretrained(TOK)

def render_prefix(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def encode(context, response):
    """returns token ids for context+response; truncates the oldest turns if too long"""
    ctx = list(context)
    resp_ids = tok(response.strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
    while True:
        p = render_prefix(ctx)
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(resp_ids) <= MAXLEN or len(ctx) <= 1:
            break
        # drop the oldest user/assistant exchange (keep system if present)
        start = 1 if ctx[0]["role"] == "system" else 0
        if len(ctx) - start <= 1:
            break
        ctx = ctx[:start] + ctx[start + 2:] if len(ctx) - start > 2 else ctx[:start] + ctx[-1:]
    ids = p_ids + resp_ids
    if len(ids) > MAXLEN:  # still too long: keep the head of the prompt and the response tail
        keep_resp = min(len(resp_ids), MAXLEN // 2)
        ids = p_ids[: MAXLEN - keep_resp] + resp_ids[-keep_resp:]
    return ids, len(p_ids)

def work(r):
    ctx = [{"role": m["role"], "content": m["content"]} for m in r["context"]]
    a, pa = encode(ctx, r["response1"])
    b, pb = encode(ctx, r["response2"])
    pref = r["overall_preference"]
    if pref < 0:
        ch, rj = a, b
    else:
        ch, rj = b, a
    return {"chosen": ch, "rejected": rj, "margin": abs(pref), "domain": r["domain"], "language": r["language"]}

if __name__ == "__main__":
    split, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in gzip.open(f"/app/data/helpsteer3/{split}.jsonl.gz", "rt")]
    keep_ties = len(sys.argv) > 3 and sys.argv[3] == "ties"
    if not keep_ties:
        rows = [r for r in rows if r["overall_preference"] != 0]
    with Pool(30, initializer=init) as p:
        res = p.map(work, rows, chunksize=64)
    with open(out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    import statistics
    L = [max(len(r["chosen"]), len(r["rejected"])) for r in res]
    print(len(res), "pairs; maxlen mean", statistics.mean(L), "median", statistics.median(L), "p95", sorted(L)[int(.95*len(L))], "max", max(L))
    print("tokens total", sum(len(r["chosen"]) + len(r["rejected"]) for r in res))
