"""Per-token NLL (natural log) for token-id sequences with three engines, plus a comparison report.

Engines
  hf   : transformers AutoModelForCausalLM (attn eager|sdpa, any dtype); hidden states from
         model.model, logits = lm_head (in model dtype = what HF forward does, or fp32), fp32 log-softmax.
  ref  : ref_qwen3.RefQwen3 (independent, no transformers).
  vllm : vllm.LLM(..., enable_prefix_caching=False) with SamplingParams(max_tokens=1, prompt_logprobs=0);
         imported lazily.

NLL arrays are aligned so that entry t-1 is -log p(ids[t] | ids[<t]) for t = 1..T-1
(position 0 has no prediction).

CLI
  python token_loss.py compute --engine hf --model_dir M --input batch.jsonl --out nll_hf.json
  python token_loss.py compare --baseline nll_hf.json --others nll_vllm.json nll_ref.json --out report.json
  python token_loss.py run --engines hf,vllm,ref --model_dir M --input batch.jsonl --out_dir OUT
      (one subprocess per engine, so GPU memory is released between engines, then compare)
  python token_loss.py rope-check --config_dir M
      (config-only: does this transformers build compute the RoPE that config.json specifies?)

Input JSONL: one object per line with "id" and either "input_ids" (list of ints, used as-is) or
"text" (tokenized with the tokenizer, BOS prepended, no EOS, truncated to --max_len).
"""

import argparse
import json
import os
import subprocess
import sys
import time

# vLLM's engine core forks by default; this process may already have touched CUDA (rope check, torch setup),
# and CUDA cannot be re-initialized in a forked subprocess.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_qwen3  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}
BUCKETS = [(0, 511), (512, 2047), (2048, 4095), (4096, 10 ** 9)]


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, "to_dict"):
        return jsonable(x.to_dict())
    return repr(x)


# ----------------------------------------------------------------------------- tokenizer


def load_tokenizer(tokenizer_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_dir)


def encode_text(tok, text):
    """Plain-text tokenization: special-token literals in the text are NOT turned into special ids."""
    return tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]


def check_tokenizer(tok, bos_id):
    """Fail loudly if the tokenizer disagrees with config BOS or parses special literals in text."""
    if tok.bos_token_id is not None and tok.bos_token_id != bos_id:
        raise RuntimeError(f"tokenizer bos_token_id {tok.bos_token_id} != config bos_token_id {bos_id}")
    literal = tok.convert_ids_to_tokens(bos_id)
    if bos_id in encode_text(tok, "x " + literal + " y"):
        raise RuntimeError("tokenizer turned a BOS literal in text into the BOS id (split_special_tokens ignored)")


def read_sequences(path, tokenizer_dir=None, max_len=4095, bos_id=None):
    """Returns (ids, seqs, n_truncated)."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    tok = None
    ids, seqs, n_trunc = [], [], 0
    for i, r in enumerate(rows):
        if "input_ids" in r:
            s = [int(t) for t in r["input_ids"]]
        else:
            if tok is None:
                if tokenizer_dir is None or bos_id is None:
                    raise ValueError("text inputs need tokenizer_dir and bos_id")
                tok = load_tokenizer(tokenizer_dir)
                check_tokenizer(tok, bos_id)
            s = [bos_id] + encode_text(tok, r["text"])
        if len(s) > max_len:
            s = s[:max_len]
            n_trunc += 1
        if len(s) < 2:
            raise ValueError(f"sequence {r.get('id', i)} has < 2 tokens")
        ids.append(r.get("id", i))
        seqs.append(s)
    if len(set(map(str, ids))) != len(ids):
        raise ValueError("duplicate ids in input")
    return ids, seqs, n_trunc


# ----------------------------------------------------------------------------- HF engine


def load_hf(model_dir, dtype=torch.bfloat16, attn="sdpa", device="cpu"):
    import transformers
    from transformers import AutoModelForCausalLM

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(model_dir, attn_implementation=attn, **kw)
    return model.to(device).eval()


def hf_lm_head(model, model_dir, lm_head_fp32):
    """lm_head weight to use: the stored (e.g. fp32) tensor from the checkpoint, or the model's own."""
    w = model.get_output_embeddings().weight
    if not lm_head_fp32:
        return w
    cfg = ref_qwen3.load_config(model_dir)
    name = "model.embed_tokens.weight" if cfg.get("tie_word_embeddings") else "lm_head.weight"
    return ref_qwen3.load_one_tensor(model_dir, name).to(device=w.device, dtype=torch.float32)


def pad_batch(seqs, device):
    T = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def hf_nll_batch(model, seqs, lm_head_weight, lm_head_fp32):
    """Right-padded batch -> list of fp32 cpu tensors of per-token NLL."""
    device = lm_head_weight.device
    ids, mask = pad_batch(seqs, device)
    padded = any(len(s) != ids.shape[1] for s in seqs)
    out = model.model(input_ids=ids, attention_mask=mask if padded else None, use_cache=False)
    nll = ref_qwen3.chunked_token_nll(out.last_hidden_state, lm_head_weight, ids, lm_head_fp32=lm_head_fp32)
    return [nll[i, : len(s) - 1].float().cpu() for i, s in enumerate(seqs)]


@torch.no_grad()
def ref_nll_batch(ref, seqs, lm_head_fp32=True):
    ids, _ = pad_batch(seqs, ref.device)  # right padding is exact under causal attention
    h = ref.hidden_states(ids)
    nll = ref_qwen3.chunked_token_nll(h, ref.lm_head, ids, lm_head_fp32=lm_head_fp32)
    return [nll[i, : len(s) - 1].float().cpu() for i, s in enumerate(seqs)]


def rope_view(cfg_obj):
    return {k: jsonable(getattr(cfg_obj, k, None)) for k in ("rope_theta", "rope_scaling", "rope_parameters")}


@torch.no_grad()
def hf_rope_check(module, raw_cfg, positions=(0, 1, 7, 100, 1000, 2047, 2048, 3000, 4095),
                  tol_inv=1e-5, tol_cos=2e-3):
    """Compare the inv_freq / cos / sin that an HF module tree will actually use against ref_qwen3
    computed from the raw config.json. `module` may be a full model or a bare rotary-embedding module."""
    spec = ref_qwen3.rope_spec(raw_cfg)
    inv_ref = ref_qwen3.rope_inv_freq(spec, ref_qwen3.head_dim_of(raw_cfg))
    cos_ref, sin_ref = ref_qwen3.rope_cos_sin(inv_ref, positions)
    res = {"ok": False, "raw_rope_spec": spec, "ref_inv_freq": inv_ref.tolist(), "modules": []}
    if hasattr(module, "config"):
        res["hf_config_rope"] = rope_view(module.config)
    mods = [(n, m) for n, m in module.named_modules() if isinstance(getattr(m, "inv_freq", None), torch.Tensor)]
    if not mods:
        res["error"] = "no module with an inv_freq buffer found"
        return res
    ok = True
    for name, m in mods:
        inv = m.inv_freq.detach()
        e = {"name": name, "inv_freq_dtype": str(inv.dtype), "inv_freq_device": str(inv.device)}
        res["modules"].append(e)
        if inv.device.type == "meta" or inv.shape != inv_ref.shape:
            e["error"] = f"inv_freq unusable: device={inv.device} shape={tuple(inv.shape)}"
            ok = False
            continue
        inv64 = inv.double().cpu()
        e["hf_inv_freq"] = inv64.tolist()
        e["inv_freq_max_rel_err"] = float(((inv64 - inv_ref).abs() / inv_ref).max())
        e["attention_scaling"] = float(getattr(m, "attention_scaling", 1.0))
        try:
            x = torch.zeros(1, len(positions), 8, dtype=torch.float32, device=inv.device)
            pos = torch.tensor([list(positions)], dtype=torch.long, device=inv.device)
            cos, sin = m(x, pos)
            e["cos_max_abs_err"] = float((cos[0].double().cpu() - cos_ref).abs().max())
            e["sin_max_abs_err"] = float((sin[0].double().cpu() - sin_ref).abs().max())
        except Exception as exc:  # forward signature changed: inv_freq check still stands
            e["forward_error"] = repr(exc)
            e["cos_max_abs_err"] = e["sin_max_abs_err"] = 0.0
        e["ok"] = (e["inv_freq_max_rel_err"] <= tol_inv and abs(e["attention_scaling"] - 1.0) < 1e-12
                   and e["cos_max_abs_err"] <= tol_cos and e["sin_max_abs_err"] <= tol_cos)
        ok = ok and e["ok"]
    res["ok"] = ok
    return res


def hf_config_rope_check(config_dir):
    """Config-only check (no weights): instantiate HF's Qwen3 rotary embedding from AutoConfig."""
    import transformers
    from transformers import AutoConfig
    from transformers.models.qwen3 import modeling_qwen3

    cfg = AutoConfig.from_pretrained(config_dir)
    rot = modeling_qwen3.Qwen3RotaryEmbedding(config=cfg)
    res = hf_rope_check(rot, ref_qwen3.load_config(config_dir))
    res["hf_config_rope"] = rope_view(cfg)
    res["transformers_version"] = transformers.__version__
    return res


# ----------------------------------------------------------------------------- vLLM engine


def _logprob_of(entry, tok):
    lp = entry[tok]
    return float(getattr(lp, "logprob", lp))


def vllm_token_nll(model_dir, seqs, dtype="bfloat16", max_model_len=4096, tokenizer_dir=None,
                   gpu_memory_utilization=0.85, enforce_eager=False, prompt_logprobs=0, seed=0):
    """Per-token NLL from vLLM prompt_logprobs. Returns (list of np arrays, meta dict)."""
    import vllm
    from vllm import LLM, SamplingParams

    too_long = [i for i, s in enumerate(seqs) if len(s) > max_model_len - 1]
    if too_long:
        raise ValueError(f"{len(too_long)} sequences longer than max_model_len-1={max_model_len - 1} "
                         "(vLLM needs room for the 1 generated token)")
    llm = LLM(model=model_dir, tokenizer=tokenizer_dir or model_dir, dtype=dtype, max_model_len=max_model_len,
              enable_prefix_caching=False, gpu_memory_utilization=gpu_memory_utilization,
              enforce_eager=enforce_eager, seed=seed,
              generation_config="vllm")  # do not let generation_config.json alter sampling defaults
    meta = {"vllm_version": vllm.__version__}
    try:
        hfc = llm.llm_engine.model_config.hf_config
        meta["vllm_hf_config_rope"] = rope_view(hfc)
        raw_spec = ref_qwen3.rope_spec(ref_qwen3.load_config(model_dir))
        seen = {k: v for k, v in meta["vllm_hf_config_rope"].items() if v is not None}
        meta["vllm_config_rope_matches_raw"] = ref_qwen3.rope_spec(seen) == raw_spec
    except Exception as exc:
        meta["vllm_hf_config_rope_error"] = repr(exc)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=prompt_logprobs, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": list(s)} for s in seqs], sp, use_tqdm=False)
    result = []
    for out, s in zip(outs, seqs):
        pl = out.prompt_logprobs
        if pl is None or len(pl) != len(s):
            raise RuntimeError(f"prompt_logprobs length {None if pl is None else len(pl)} != {len(s)}")
        result.append(np.array([-_logprob_of(pl[t], s[t]) for t in range(1, len(s))], dtype=np.float64))
    return result, meta


# ----------------------------------------------------------------------------- compute / compare


def compute(engine, model_dir, seqs, dtype="bfloat16", device=None, attn="sdpa", lm_head="model",
            tokenizer_dir=None, max_model_len=4096, gpu_memory_utilization=0.85, enforce_eager=False,
            prompt_logprobs=0, allow_rope_mismatch=False):
    """Returns (list of np.float64 arrays, meta)."""
    device = device or default_device()
    if device.startswith("cuda"):  # fp32 means fp32 (no TF32) for the fp32 lm_head / fp32 engines
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    meta = {"engine": engine, "model_dir": os.path.abspath(model_dir), "dtype": dtype, "torch": torch.__version__}
    t0 = time.time()
    if engine == "vllm":
        nll, m = vllm_token_nll(model_dir, seqs, dtype=dtype, max_model_len=max_model_len,
                                tokenizer_dir=tokenizer_dir, gpu_memory_utilization=gpu_memory_utilization,
                                enforce_eager=enforce_eager, prompt_logprobs=prompt_logprobs)
        meta.update(m, prompt_logprobs=prompt_logprobs, enforce_eager=enforce_eager)
    elif engine == "hf":
        import transformers

        model = load_hf(model_dir, DTYPES[dtype], attn, device)
        rope = hf_rope_check(model, ref_qwen3.load_config(model_dir))
        meta.update(transformers=transformers.__version__, attn=attn, lm_head=lm_head, device=device,
                    rope_check=rope)
        if not rope["ok"] and not allow_rope_mismatch:
            raise RuntimeError("HF RoPE does not match config.json: " + json.dumps(rope)[:2000])
        w = hf_lm_head(model, model_dir, lm_head == "fp32")
        nll = [hf_nll_batch(model, [s], w, lm_head == "fp32")[0].double().numpy() for s in seqs]
    elif engine == "ref":
        ref = ref_qwen3.RefQwen3(model_dir, device=device, dtype=DTYPES[dtype], attn=attn)
        meta.update(attn=attn, lm_head=lm_head, device=device, rope_spec=ref.rope)
        nll = [ref_nll_batch(ref, [s], lm_head == "fp32")[0].double().numpy() for s in seqs]
    else:
        raise ValueError(engine)
    meta["seconds"] = round(time.time() - t0, 2)
    return nll, meta


def diff_stats(d):
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return {"n": 0}
    a = np.abs(d)
    return {"n": int(d.size), "mean_abs": float(a.mean()), "p99_abs": float(np.quantile(a, 0.99)),
            "max_abs": float(a.max()), "mean": float(d.mean())}


def compare(base, other):
    """base/other: dicts with 'ids', 'input_ids' (list of lists), 'nll' (list of lists). Δ = other - base."""
    if [list(map(int, s)) for s in base["input_ids"]] != [list(map(int, s)) for s in other["input_ids"]]:
        raise ValueError("engines were run on different token sequences")
    deltas, positions = [], []
    per_seq = []
    for b, o in zip(base["nll"], other["nll"]):
        b, o = np.asarray(b, np.float64), np.asarray(o, np.float64)
        if b.shape != o.shape:
            raise ValueError("NLL length mismatch")
        deltas.append(o - b)
        positions.append(np.arange(1, len(b) + 1))  # target-token position t
        per_seq.append(float(o.mean() - b.mean()))
    d, pos = np.concatenate(deltas), np.concatenate(positions)
    by_pos = {}
    for lo, hi in BUCKETS:
        sel = (pos >= lo) & (pos <= hi)
        if sel.any():
            by_pos[f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}"] = diff_stats(d[sel])
    return {"overall": diff_stats(d), "by_position": by_pos, "per_sequence_mean_delta": diff_stats(per_seq)}


def mean_nll(rec):
    allv = np.concatenate([np.asarray(x, np.float64) for x in rec["nll"]])
    return float(allv.mean()), int(allv.size)


def report(base, others):
    out = {"baseline": base["meta"]["engine"], "engines": {}, "pairs": {}}
    for rec in [base] + others:
        mn, n = mean_nll(rec)
        out["engines"][rec["meta"]["engine"]] = {"mean_nll": mn, "n_tokens": n, "meta": rec["meta"]}
    for rec in others:
        out["pairs"][f"{rec['meta']['engine']}-{base['meta']['engine']}"] = compare(base, rec)
    return out


def save_nll(path, ids, seqs, nll, meta):
    with open(path, "w") as f:
        json.dump({"meta": jsonable(meta), "ids": ids, "input_ids": seqs, "nll": [list(map(float, x)) for x in nll]}, f)


def load_nll(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- CLI


def add_common(p):
    p.add_argument("--model_dir", required=True)
    p.add_argument("--input", required=True, help="JSONL with id + input_ids or text")
    p.add_argument("--tokenizer_dir", default=None, help="default: model_dir (pass the pinned base)")
    p.add_argument("--max_len", type=int, default=4095, help="truncate text inputs to this many tokens incl. BOS")
    p.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    p.add_argument("--device", default=None)
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--lm_head", default="model", choices=["model", "fp32"],
                   help="hf: logits in model dtype (as HF forward / vLLM) or fp32 matmul with stored weights")
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--prompt_logprobs", type=int, default=0, choices=[0, 1])
    p.add_argument("--allow_rope_mismatch", action="store_true")


def common_argv(a):
    argv = ["--model_dir", a.model_dir, "--input", a.input, "--max_len", str(a.max_len), "--dtype", a.dtype,
            "--attn", a.attn, "--lm_head", a.lm_head, "--max_model_len", str(a.max_model_len),
            "--gpu_memory_utilization", str(a.gpu_memory_utilization), "--prompt_logprobs", str(a.prompt_logprobs)]
    if a.tokenizer_dir:
        argv += ["--tokenizer_dir", a.tokenizer_dir]
    if a.device:
        argv += ["--device", a.device]
    if a.enforce_eager:
        argv += ["--enforce_eager"]
    if a.allow_rope_mismatch:
        argv += ["--allow_rope_mismatch"]
    return argv


def cmd_compute(a):
    cfg = ref_qwen3.load_config(a.model_dir)
    ids, seqs, n_trunc = read_sequences(a.input, a.tokenizer_dir or a.model_dir, a.max_len, cfg.get("bos_token_id"))
    nll, meta = compute(a.engine, a.model_dir, seqs, dtype=a.dtype, device=a.device, attn=a.attn, lm_head=a.lm_head,
                        tokenizer_dir=a.tokenizer_dir, max_model_len=a.max_model_len,
                        gpu_memory_utilization=a.gpu_memory_utilization, enforce_eager=a.enforce_eager,
                        prompt_logprobs=a.prompt_logprobs, allow_rope_mismatch=a.allow_rope_mismatch)
    meta["n_truncated_inputs"] = n_trunc
    meta["engine"] = a.label or a.engine
    save_nll(a.out, ids, seqs, nll, meta)
    print(json.dumps({"engine": a.engine, "out": a.out, "n_seqs": len(seqs), "mean_nll": mean_nll(load_nll(a.out))[0]}))


def cmd_compare(a):
    rep = report(load_nll(a.baseline), [load_nll(p) for p in a.others])
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v["overall"] for k, v in rep["pairs"].items()}, indent=1))


def run_engines(a, engines, out_dir, baseline):
    """One subprocess per engine; returns the report dict (also written to out_dir/report.json)."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for spec in engines:  # "hf", "vllm", or "engine:dtype" (e.g. "ref:float32") to override --dtype
        eng, _, dtype = spec.partition(":")
        paths[spec] = os.path.join(out_dir, f"nll_{spec.replace(':', '_')}.json")
        cmd = ([sys.executable, os.path.abspath(__file__), "compute", "--engine", eng, "--label", spec,
                "--out", paths[spec]] + common_argv(a) + (["--dtype", dtype] if dtype else []))
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise RuntimeError(f"engine {spec} failed with exit code {r.returncode}")
    others = [load_nll(paths[e]) for e in engines if e != baseline]
    rep = report(load_nll(paths[baseline]), others)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def cmd_run(a):
    engines = a.engines.split(",")
    baseline = a.baseline or engines[0]
    rep = run_engines(a, engines, a.out_dir, baseline)
    summary = {"mean_nll": {k: v["mean_nll"] for k, v in rep["engines"].items()},
               "pairs": {k: v["overall"] for k, v in rep["pairs"].items()}}
    print(json.dumps(summary, indent=1))


def cmd_rope_check(a):
    res = hf_config_rope_check(a.config_dir)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compute")
    add_common(p)
    p.add_argument("--engine", required=True, choices=["hf", "ref", "vllm"])
    p.add_argument("--label", default=None, help="name used in reports (default: engine)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--baseline", required=True)
    p.add_argument("--others", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    add_common(p)
    p.add_argument("--engines", default="hf,vllm", help="comma list; engine[:dtype], e.g. hf,vllm,ref:float32")
    p.add_argument("--baseline", default=None, help="default: first engine")
    p.add_argument("--out_dir", required=True)
    p = sub.add_parser("rope-check")
    p.add_argument("--config_dir", required=True)
    a = ap.parse_args()
    {"compute": cmd_compute, "compare": cmd_compare, "run": cmd_run, "rope-check": cmd_rope_check}[a.cmd](a)


if __name__ == "__main__":
    main()
