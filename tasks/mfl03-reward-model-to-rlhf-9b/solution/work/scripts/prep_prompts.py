"""Split the prompt pool: a held-out eval set (never trained on) and shuffled training chunks."""
import gzip, json, random, collections, hashlib
from multiprocessing import Pool
from transformers import AutoTokenizer
tok = None
def init():
    global tok
    tok = AutoTokenizer.from_pretrained("/model-cache/qwen35_9b")
def ntok(p):
    return len(tok(p, add_special_tokens=False)["input_ids"])
if __name__ == "__main__":
    rows = [json.loads(l) for l in gzip.open("/app/data/prompt_pool.jsonl.gz", "rt")]
    seen, uniq = set(), []
    for r in rows:
        k = " ".join(r["prompt"].lower().split())
        if not k or k in seen:
            continue
        seen.add(k); uniq.append(r)
    print("unique", len(uniq), "of", len(rows))
    with Pool(30, initializer=init) as p:
        lens = p.map(ntok, [r["prompt"] for r in uniq], chunksize=256)
    for r, n in zip(uniq, lens):
        r["ntok"] = n
    ok = [r for r in uniq if 2 <= r["ntok"] <= 3000]
    print("len-ok", len(ok))
    rng = random.Random(1234)
    rng.shuffle(ok)
    # held-out eval: 600 prompts, natural category mix
    ev = ok[:600]; rest = ok[600:]
    with open("/app/work/data/eval_prompts.jsonl", "w") as f:
        for r in ev:
            f.write(json.dumps({"prompt_id": r["prompt_id"], "prompt": r["prompt"], "category": r["category"], "language": r["language"]}, ensure_ascii=False) + "\n")
    with open("/app/work/data/train_prompts.jsonl", "w") as f:
        for r in rest:
            f.write(json.dumps({"prompt_id": r["prompt_id"], "prompt": r["prompt"], "category": r["category"], "language": r["language"]}, ensure_ascii=False) + "\n")
    print("eval", collections.Counter(r["category"] for r in ev))
    print("train", len(rest), collections.Counter(r["category"] for r in rest))
