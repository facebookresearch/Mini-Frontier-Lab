"""Request file from the public DAPO training prompts: P prompts x S samples, shuffled prompts (seed)."""
import argparse, json, random
import pandas as pd
from transformers import AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--prompts", type=int, default=1536)
ap.add_argument("--samples", type=int, default=2); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--skip", type=int, default=0); ap.add_argument("--data", default="/app/tasks/dapo/train.parquet")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained("/model-cache/base")
data = pd.read_parquet(a.data)
order = list(range(len(data))); random.Random(a.seed).shuffle(order)
reqs = []
for i in order[a.skip:a.skip + a.prompts]:
    row = data.iloc[i]
    ids = tok.apply_chat_template(list(row["prompt"]), add_generation_prompt=True, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    for s in range(a.samples):
        reqs.append({"rid": f"{i}-{s}", "prompt_ids": [int(x) for x in ids]})
json.dump(reqs, open(a.out, "w"))
print(len(reqs), "requests; prompt len mean", sum(len(r["prompt_ids"]) for r in reqs) / len(reqs))
