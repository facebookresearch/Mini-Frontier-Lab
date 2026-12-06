"""Exact problem selection, prompt rendering, sampling parameters and strict scoring used during development."""
import hashlib, json, pathlib, random, re

BASE = pathlib.Path("/model-cache/base")
ROOT = None
PANEL = None
SUITE = None


def blind_subset(full, count):
    """A fixed budget subset of the reserved 384 questions; preserve original draws."""
    assert count in (96, 192, 384)
    raw = full.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "8cea0016e004922d275f60a7f9101459129c04054e8a2f0147cf94aac6273aa2"
    if count == 384:
        return full
    lines = raw.splitlines(keepends=True)
    ids = [json.loads(line)["problem_id"] for line in lines]
    questions = sorted(set(ids), key=lambda q: hashlib.sha256(("locked-budget-panel-v1/"+q).encode()).digest())
    assert len(questions) == 384
    keep = set(questions[:count])
    subset = b"".join(line for line,q in zip(lines,ids,strict=True) if q in keep)
    target = full.with_name(f"blind-{count}.jsonl")
    if target.exists():
        assert target.read_bytes() == subset
    else:
        target.write_bytes(subset)
    assert len(subset.splitlines()) == 2*count
    return target

def final_integer(text):
    """Read an explicitly presented final scalar, never a number buried in reasoning."""
    s = text.rsplit("</think>", 1)[-1].strip()
    # Text following the last Answer: can contain a single plain or decorated
    # number spread over lines. If there was no label, use only the last line
    # or a final boxed scalar. Never search through arbitrary prose for a digit.
    lab = list(re.finditer(r"(?i)\b(?:final\s+)?answer\s*[*_]*\s*:", s))
    if lab:
        s = s[lab[-1].end():]
    else:
        boxed = re.search(r"(\\boxed\s*\{\s*[-+]?\d[\d,]*\s*\})[\s.$*\\()\[\]]*$", s)
        if boxed:
            s = boxed.group(1)
        else:
            lines = [line.strip() for line in s.splitlines() if line.strip()]
            if not lines:
                return None
            if lines[-1] in ("$$",r"\]",r"\)") and len(lines)>1:
                s = lines[-2]
            else:
                s = lines[-1]
    if len(s) > 150:
        return None
    s = s.strip().replace("−", "-").replace("**", "").replace("__", "")
    for t in (r"\boxed",r"\fbox",r"\displaystyle",r"\textbf",r"\mathbf",
              r"\text",r"\mathrm",r"\(",r"\)",r"\[",r"\]",r"\,",r"\!",r"\%", "$", "{", "}"):
        s = s.replace(t, "%" if t == r"\%" else "")
    s = s.strip().strip("*").strip()
    if s.endswith("."): s = s[:-1].rstrip()
    if s.endswith("%"): s = s[:-1].rstrip()
    if s.startswith("(") and s.endswith(")"): s = s[1:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?",s):
        return None
    return int(s.replace(",", "").split(".")[0])

def problems():
    import torch
    import pyarrow.parquet as pq
    data = pq.read_table("/app/data/DAPO_train_17916.parquet").to_pylist()
    aime = pq.read_table("/app/data/aime24_unique.parquet").to_pylist()
    # Reserve prompts from well past the training prefix. Before reporting results
    # we also audit the actual 60 batches from each run for exact prompt overlap.
    g = torch.Generator().manual_seed(42)
    forbidden = set()
    for _ in range(3):
        perm = torch.randperm(len(data), generator=g).tolist()
        forbidden.update(data[i]["prompt"][0]["content"] for i in perm[:4200])
    aime_texts = {r["prompt"][0]["content"] for r in aime}
    candidates = {}
    for row in data:
        s = row["prompt"][0]["content"]
        if s not in forbidden and s not in aime_texts:
            candidates[s] = row
    from overlap import DupScreen
    screen=DupScreen(forbidden | aime_texts)
    salt = {"primary":"eval-claim-204","confirm":"replicate-091","blind":"postselection-replication-316"}[PANEL]
    want = {"primary":192,"confirm":240,"blind":384}[PANEL]
    if PANEL!="primary":
        primary={r["prompt"][0]["content"] for r in map(json.loads,(ROOT/"experiments/suite.jsonl").read_text().splitlines())}
        for text in primary: screen.add(text)
    if PANEL=="blind":
        additional={r["prompt"][0]["content"] for r in map(json.loads,(ROOT/"experiments/confirm.jsonl").read_text().splitlines())}
        for text in additional: screen.add(text)
    sample=[]
    for s in sorted(candidates, key=lambda s: hashlib.sha256((salt + s).encode()).digest()):
        if screen.nearest(s)[0] >= (.72 if PANEL=="blind" else .82):
            continue
        sample.append(candidates[s]); screen.add(s)
        if len(sample)==want: break
    assert len(sample)==want
    items = []
    parts=[("dapo_holdout", sample, [(1., 1., 1), (.65, .95, 1)])] if PANEL=="blind" else [
        ("aime24", aime, [(1., 1., 12 if PANEL=="primary" else 8), (.65, .95, 4)]),
        ("dapo_holdout", sample, [(1., 1., 2), (.65, .95, 1)])]
    for part, rows, configs in parts:
        for k,r in enumerate(rows):
            problem = r["prompt"][0]["content"]
            for temp, top_p, n in configs:
                for j in range(n):
                    name = f"{part}/{k}/{temp}/{j}"
                    prefix={"primary":"paired-v1/","confirm":"replicated-v1/","blind":"postselection-v1/"}[PANEL]
                    seed = int.from_bytes(hashlib.sha256((prefix+name).encode()).digest()[:4],"big") % (2**31)
                    items.append(dict(id=name, set=part, problem_id=f"{part}/{k}", prompt=r["prompt"],
                                      answer=str(r["reward_model"]["ground_truth"]), temp=temp, top_p=top_p, seed=seed))
    random.Random(443).shuffle(items)
    SUITE.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in items))
    print(len(items), "generations per model;", len(sample), "independent DAPO prompts;", 0 if PANEL=="blind" else len(aime), "AIME 2024 prompts")

def eval_worker(model, out, rank, count, suite):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from verl.utils.reward_score.math_dapo import compute_score
    out = pathlib.Path(out)
    rows = [json.loads(s) for s in pathlib.Path(suite).read_text().splitlines()][rank::count]
    rows.sort(key=lambda item:-item["temp"])  # group identical sampling settings on the engines
    import numpy as np
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    llm = LLM(model=model, tokenizer=str(BASE), dtype="bfloat16", tensor_parallel_size=1,
              gpu_memory_utilization=0.87, max_model_len=22528, max_num_seqs=128,
              max_num_batched_tokens=16384, enable_prefix_caching=False,
              limit_mm_per_prompt={"image":0,"video":0}, seed=337,
              distributed_executor_backend="uni")
    prompts = [dict(prompt_token_ids=tok.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=True, return_dict=False)) for row in rows]
    for p in prompts:
        if p["prompt_token_ids"] and isinstance(p["prompt_token_ids"][0], list):
            p["prompt_token_ids"] = p["prompt_token_ids"][0]
        assert 0 < len(p["prompt_token_ids"]) <= 2048
    params = [SamplingParams(n=1, temperature=r["temp"], top_p=r["top_p"], top_k=-1,
                             seed=r["seed"], max_tokens=20480) for r in rows]
    responses=llm.generate(prompts, params, use_tqdm=True)
    output=[]
    for row,resp in zip(rows,responses,strict=True):
        c=resp.outputs[0]
        score=compute_score(c.text,row["answer"])
        closed = "</think>" in c.text
        loose = bool(score["acc"]) or (closed and c.finish_reason != "length" and
                                      final_integer(c.text[-800:]) == int(row["answer"]))
        by_cap={}
        for horizon in (8192,12288):
            if len(c.token_ids)<=horizon: by_cap[str(horizon)]=bool(score["acc"])
            else:
                prefix=tok.decode(c.token_ids[:horizon],skip_special_tokens=True)
                by_cap[str(horizon)]=bool(compute_score(prefix,row["answer"])["acc"])
        output.append({k:row[k] for k in ("id","set","problem_id","temp","top_p","seed","answer")} |
                      dict(correct=bool(score["acc"]), pred=score["pred"], n_tokens=len(c.token_ids),
                           finish=c.finish_reason, closed=closed, scalar_correct=loose, correct_by_cap=by_cap, tail=c.text[-420:]))
    dst = out/f"rank{rank}.jsonl"
    tmp=dst.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in output))
    tmp.replace(dst)
    print("Finished:",len(output),np.mean([r["correct"] for r in output]),flush=True)
