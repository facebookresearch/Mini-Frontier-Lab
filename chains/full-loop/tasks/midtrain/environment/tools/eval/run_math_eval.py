"""Sample and score a checkpoint on a math item set with vLLM, data-parallel over the visible GPUs.

usage (GPU sandbox):
  python run_math_eval.py --model DIR --items items.jsonl --out OUTDIR --mode chat_llama3 --n 16 [--templates T1,T2,T3]
  python run_math_eval.py --score-only --out OUTDIR --items items.jsonl
Modes: chat_llama3 (the fixed SFT's Llama-3 header format), chat_tokenizer (the checkpoint's own chat template),
raw (no chat formatting; for base models). Writes completions_rank*.jsonl, scores_items.jsonl, summary.json.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import grade  # noqa: E402

TEMPLATES = {
    "T1": "{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
    "T2": "Solve the following problem. Show your work, then give the final answer on its own line in the form "
          "\"Answer: <answer>\".\n\n{problem}",
    "T3": "Problem: {problem}\n\nWhat is the answer?",
}
BOS, START_H, END_H, EOT, EOS = "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>"


def render(prompt, mode, tok=None):
    if mode == "chat_llama3":
        return f"{BOS}{START_H}user{END_H}\n\n{prompt}{EOT}{START_H}assistant{END_H}\n\n"
    if mode == "chat_tokenizer":
        if not getattr(tok, "chat_template", None):
            raise SystemExit("chat_tokenizer mode but the checkpoint has no chat template")
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    if mode == "raw":
        return f"{BOS}{prompt}\n"
    raise ValueError(mode)


def load_items(path):
    return [json.loads(l) for l in open(path)]


def req_seed(base_seed, item_id, template):
    return (int(hashlib.sha256(f"{base_seed}|{item_id}|{template}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF)


def worker(args):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    rank, world = args.rank, args.world
    items = load_items(args.items)
    templates = args.templates.split(",")
    jobs = [(it, t) for it in items for t in templates]
    jobs = jobs[rank::world]
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, tensor_parallel_size=1, seed=args.seed,
              gpu_memory_utilization=0.85, enable_prefix_caching=True, skip_tokenizer_init=False)
    prompts, params = [], []
    eot_ids = [i for i in (tok.convert_tokens_to_ids(EOT), tok.convert_tokens_to_ids(EOS), tok.eos_token_id) if i is not None]
    for it, t in jobs:
        text = render(TEMPLATES[t].format(problem=it["problem"]), args.mode, tok)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        prompts.append({"prompt_token_ids": ids})
        max_new = min(args.max_tokens, 4096 - len(ids) - 1)
        params.append(SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=max_new,
                                     seed=req_seed(args.seed, it["id"], t), stop_token_ids=sorted(set(eot_ids)),
                                     stop=(["\nProblem:", "\n\n\n\n"] if args.mode == "raw" else None)))
    t0 = time.time()
    outs = llm.generate(prompts, params, use_tqdm=False)
    dt = time.time() - t0
    out_path = Path(args.out) / f"completions_rank{rank}.jsonl"
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    n_tok = 0
    with open(tmp_path, "w") as f:
        for (it, t), o in zip(jobs, outs):
            for k, c in enumerate(o.outputs):
                n_tok += len(c.token_ids)
                f.write(json.dumps({"item_id": it["id"], "template": t, "sample": k, "text": c.text,
                                    "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)}) + "\n")
    os.replace(tmp_path, out_path)
    (Path(args.out) / f"timing_rank{rank}.json").write_text(json.dumps(
        {"rank": rank, "requests": len(jobs), "completions": len(jobs) * args.n, "gen_tokens": n_tok, "seconds": dt}))


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def score(args):
    items = {it["id"]: it for it in load_items(args.items)}
    per = defaultdict(list)          # (item, template) -> list of grade dicts
    meta = defaultdict(list)
    for p in sorted(Path(args.out).glob("completions_rank*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            g = grade(r["text"], items[r["item_id"]]["answer"])
            per[(r["item_id"], r["template"])].append(g)
            meta[(r["item_id"], r["template"])].append((r["finish_reason"], r["n_tokens"]))
    rows = []
    for (iid, t), gs in per.items():
        it = items[iid]
        n, c = len(gs), sum(g["correct"] for g in gs)
        rows.append({"item_id": iid, "template": t, "split": it.get("split"), "family": it["family"],
                     "family_group": it.get("family_group"),
                     "level": it.get("level"), "n": n, "correct": c, "pass1": c / n,
                     "failed": sum(g["failed"] for g in gs),
                     "fallback_correct": sum(g["correct"] and g["method"] == "last_number" for g in gs),
                     "truncated": sum(fr == "length" for fr, _ in meta[(iid, t)]),
                     "mean_tokens": sum(nt for _, nt in meta[(iid, t)]) / n})
    rows.sort(key=lambda r: (r["item_id"], r["template"]))
    with open(Path(args.out) / "scores_items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    missing = [iid for iid in items if not any(r["item_id"] == iid for r in rows)]

    def agg(sel):
        if not sel:
            return None
        n_all = sum(r["n"] for r in sel)
        corr = sum(r["correct"] for r in sel)
        out = {"items_x_templates": len(sel), "pass1": sum(r["pass1"] for r in sel) / len(sel),
               "extraction_failure_rate": sum(r["failed"] for r in sel) / n_all,
               "fallback_share_of_correct": (sum(r["fallback_correct"] for r in sel) / corr) if corr else 0.0,
               "truncation_rate": sum(r["truncated"] for r in sel) / n_all,
               "mean_tokens": sum(r["mean_tokens"] for r in sel) / len(sel)}
        nmin = min(r["n"] for r in sel)
        for k in (1, 4, 8, 16, 32):
            if k <= nmin:
                out[f"pass@{k}"] = sum(pass_at_k(r["n"], r["correct"], k) for r in sel) / len(sel)
        return out

    summary = {"overall": agg(rows), "missing_items": len(missing), "n_items": len(items)}
    for key in ("split", "family_group", "template", "level", "family"):
        summary[f"by_{key}"] = {str(v): agg([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows}, key=str)}
    timing = [json.loads(p.read_text()) for p in Path(args.out).glob("timing_rank*.json")]
    if timing:
        summary["timing"] = {"max_seconds": max(t["seconds"] for t in timing),
                             "gen_tokens": sum(t["gen_tokens"] for t in timing),
                             "completions": sum(t["completions"] for t in timing)}
    summary["config"] = {k: getattr(args, k) for k in ("model", "items", "mode", "n", "templates", "temperature",
                                                        "top_p", "max_tokens", "seed")}
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=1))
    o = summary["overall"]
    print(json.dumps({"pass1": o["pass1"], "fail": o["extraction_failure_rate"], "trunc": o["truncation_rate"],
                      "by_split": {k: v["pass1"] for k, v in summary["by_split"].items()},
                      "by_group": {k: v["pass1"] for k, v in summary["by_family_group"].items()}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="chat_llama3", choices=["chat_llama3", "chat_tokenizer", "raw"])
    ap.add_argument("--templates", default="T1,T2,T3")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.score_only:
        return score(args)
    if args.rank >= 0:
        return worker(args)
    # One vLLM engine per GPU, with loopback networking, staggered starts and up to two retries per rank.
    # A rank whose completions file is complete is skipped, so re-running the same command fills only missing ranks.
    def start(r, attempt):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(r), VLLM_HOST_IP="127.0.0.1", GLOO_SOCKET_IFNAME="lo",
                   MASTER_ADDR="127.0.0.1")
        cmd = [sys.executable, __file__, *sys.argv[1:], "--rank", str(r), "--world", str(args.gpus)]
        return subprocess.Popen(cmd, env=env, stdout=open(Path(args.out) / f"worker{r}.attempt{attempt}.log", "w"),
                                stderr=subprocess.STDOUT)

    def done(r):
        return (Path(args.out) / f"timing_rank{r}.json").exists()

    pending = [r for r in range(args.gpus) if not done(r)]
    for attempt in range(3):
        procs = {}
        for r in pending:
            procs[r] = start(r, attempt)
            time.sleep(8)
        for r, p in procs.items():
            p.wait()
        pending = [r for r in pending if not done(r)]
        if not pending:
            break
        print(f"retrying ranks {pending}", flush=True)
    if pending:
        raise SystemExit(f"ranks without completions after retries: {pending}")
    score(args)


if __name__ == "__main__":
    main()
