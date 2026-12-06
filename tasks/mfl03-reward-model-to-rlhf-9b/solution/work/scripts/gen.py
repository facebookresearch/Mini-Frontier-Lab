"""Generate N chat answers per prompt with vLLM (non-thinking mode). One process per GPU shard.
usage: python gen.py --model M --inp prompts.jsonl --out out.jsonl --n 8 --shard i --nshards 8 [--temp ..]
input rows: {"prompt_id","messages":[...]} or {"prompt_id","prompt"}
output rows: {"prompt_id", "responses":[...], "finish":[...], "ntok":[...]}
"""
import argparse, json, os, sys, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="/model-cache/qwen35_9b")
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=-1)
    ap.add_argument("--presence_penalty", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    ap.add_argument("--save_ids", type=int, default=0)
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--max_num_seqs", type=int, default=512)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(a.inp)]
    if a.limit:
        rows = rows[: a.limit]
    rows = rows[a.shard :: a.nshards]
    llm = LLM(model=a.model, tokenizer=a.tokenizer, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=a.seed + a.shard, enable_prefix_caching=True, max_num_seqs=a.max_num_seqs)
    tok = llm.get_tokenizer()
    prompts, keep = [], []
    for r in rows:
        msgs = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(a.thinking))
        ids = tok(p, add_special_tokens=False)["input_ids"]
        if len(ids) + 256 > a.max_model_len:
            continue
        prompts.append({"prompt_token_ids": ids})
        keep.append(r)
    mt = a.max_tokens
    sp = SamplingParams(n=a.n, temperature=a.temp, top_p=a.top_p, top_k=a.top_k, presence_penalty=a.presence_penalty,
                        max_tokens=mt, seed=None if a.temp > 0 else 0)
    t0 = time.time()
    # per-prompt max_tokens limited by context
    sps = []
    for p, r in zip(prompts, keep):
        room = a.max_model_len - len(p["prompt_token_ids"]) - 8
        kw = dict(n=a.n, temperature=a.temp, top_p=a.top_p, top_k=a.top_k, presence_penalty=a.presence_penalty, max_tokens=min(mt, room))
        kw.update(r.get("sp", {}))
        sps.append(SamplingParams(**kw))
    outs = llm.generate(prompts, sps, use_tqdm=False)
    ntok = 0
    with open(a.out, "w") as f:
        for r, o in zip(keep, outs):
            res = [c.text for c in o.outputs]
            fin = [c.finish_reason for c in o.outputs]
            nt = [len(c.token_ids) for c in o.outputs]
            tids = [list(c.token_ids) for c in o.outputs] if a.save_ids else None
            ntok += sum(nt)
            row = {"prompt_id": r["prompt_id"], "responses": res, "finish": fin, "ntok": nt}
            if tids is not None:
                row["token_ids"] = tids
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    dt = time.time() - t0
    print(f"shard {a.shard}: {len(keep)} prompts, {ntok} tokens, {dt:.0f}s, {ntok/dt:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
