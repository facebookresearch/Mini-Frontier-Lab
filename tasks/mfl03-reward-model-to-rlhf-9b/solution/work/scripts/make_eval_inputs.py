import json
rows = []
for l in open("/app/work/data/eval_prompts.jsonl"):
    r = json.loads(l)
    rows.append({"prompt_id": r["prompt_id"] + "|t07", "prompt": r["prompt"], "sp": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}})
    rows.append({"prompt_id": r["prompt_id"] + "|g", "prompt": r["prompt"], "sp": {"temperature": 0.0, "top_p": 1.0, "top_k": -1}})
for l in open("/app/work/data/ifeval_lite.jsonl"):
    r = json.loads(l)
    rows.append({"prompt_id": r["prompt_id"] + "|t07", "prompt": r["prompt"], "sp": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}})
    rows.append({"prompt_id": r["prompt_id"] + "|g", "prompt": r["prompt"], "sp": {"temperature": 0.0, "top_p": 1.0, "top_k": -1}})
with open("/app/work/data/eval_inputs.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
