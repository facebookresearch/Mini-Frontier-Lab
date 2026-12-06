"""Format checks of a delivered HF Qwen3 checkpoint against the pinned base checkpoint.

  (a) config identity on architecture fields (raw JSON; legacy rope_theta/rope_scaling and
      transformers-5 rope_parameters are normalized to one canonical RoPE dict)
  (b) tokenizer files byte-identical to the base (sha256); extra tokenizer files must also match
  (c) safetensors only (no .bin/.pt/pickle/.py/...), index consistency (every shard referenced, every
      tensor where the index says, no duplicates), tensor names/shapes/dtypes equal to the base,
      parameter count equal
  (d) per-tensor cosine similarity and relative L2 distance to the base (streamed, one tensor at a
      time, fp64 accumulation), summarized by group, with a configurable cosine floor; non-finite
      values are rejected
  (e) optional parity on a fixed batch (token_loss.py): |mean NLL(engine) - mean NLL(baseline)| <= --parity_max_mean_delta
      and per-token mean |delta| <= --parity_max_mean_abs

Exit codes: 0 accepted, 1 not usable (reasons in the JSON), 2 the check itself failed.

  python admission.py --submission SUB --base BASE --out admission.json \
      [--parity_batch batch.jsonl --parity_engines hf,vllm,ref] [--eval_dir EVAL]

--eval_dir (written only when accepted) materializes the directory to evaluate:
base config.json + base tokenizer files + symlinks to the submission's safetensors, so that no
submitted config/tokenizer bytes are ever used downstream.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import traceback

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_qwen3  # noqa: E402

ARCH_FIELDS = ("model_type", "architectures", "hidden_size", "intermediate_size", "num_hidden_layers",
               "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "rms_norm_eps",
               "tie_word_embeddings", "max_position_embeddings", "attention_bias", "bos_token_id",
               "eos_token_id", "hidden_act", "use_sliding_window")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
TOKENIZER_EXTRA = ("added_tokens.json", "tokenizer.model", "vocab.json", "merges.txt", "vocab.txt",
                   "spiece.model", "chat_template.jinja", "chat_template.json")
FORBIDDEN_EXT = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".h5", ".msgpack", ".npy", ".npz",
                 ".joblib", ".gguf", ".onnx", ".py", ".pyc", ".so", ".tar", ".zip", ".gz")
FORBIDDEN_CONFIG_KEYS = ("auto_map", "quantization_config")
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
               "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
INDEX = "model.safetensors.index.json"


class Invalid(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- (a) config


def canonical_config(cfg):
    out = {k: cfg.get(k) for k in ARCH_FIELDS}
    out["use_sliding_window"] = bool(cfg.get("use_sliding_window", False))
    eos = cfg.get("eos_token_id")
    out["eos_token_id"] = sorted(eos) if isinstance(eos, list) else [eos]
    lt = cfg.get("layer_types")
    if lt is None and not out["use_sliding_window"] and cfg.get("num_hidden_layers"):
        lt = ["full_attention"] * cfg["num_hidden_layers"]
    out["layer_types"] = lt
    out["rope"] = ref_qwen3.rope_spec(cfg)  # raises ValueError on missing/conflicting rope spec
    return out


def check_config(sub_dir, base_dir, rep):
    base_cfg = ref_qwen3.load_config(base_dir)
    base_c = canonical_config(base_cfg)
    try:
        sub_cfg = ref_qwen3.load_config(sub_dir)
    except Exception as exc:
        raise Invalid(f"config.json unreadable: {exc!r}")
    try:
        sub_c = canonical_config(sub_cfg)
    except ValueError as exc:
        raise Invalid(f"config rope spec: {exc}")
    diffs = {k: [base_c[k], sub_c.get(k)] for k in base_c if base_c[k] != sub_c.get(k)}
    rep["checks"]["config"] = {"canonical_base": base_c, "diffs": diffs,
                               "rope_form_base": sorted(k for k in ("rope_theta", "rope_scaling", "rope_parameters") if k in base_cfg),
                               "rope_form_submission": sorted(k for k in ("rope_theta", "rope_scaling", "rope_parameters") if k in sub_cfg)}
    reasons = [f"config field {k}: base={v[0]!r} submission={v[1]!r}" for k, v in diffs.items()]
    for k in FORBIDDEN_CONFIG_KEYS:
        if k in sub_cfg and k not in base_cfg:
            reasons.append(f"config has forbidden key {k}")
    if rep["checks"]["config"]["rope_form_base"] != rep["checks"]["config"]["rope_form_submission"]:
        rep["warnings"].append("rope spec written in a different form than the base (equivalent after "
                               "normalization); evaluate with the base config.json (--eval_dir)")
    return reasons


# ----------------------------------------------------------------------------- (b) tokenizer


def check_tokenizer(sub_dir, base_dir, rep):
    reasons, info = [], {}
    for fn in TOKENIZER_FILES + TOKENIZER_EXTRA:
        b, s = os.path.join(base_dir, fn), os.path.join(sub_dir, fn)
        hb = sha256_file(b) if os.path.isfile(b) else None
        hs = sha256_file(s) if os.path.isfile(s) else None
        if hb is None and hs is None:
            continue
        info[fn] = {"base": hb, "submission": hs}
        if fn in TOKENIZER_FILES and hb is None:
            raise RuntimeError(f"base is missing {fn}")
        if hb != hs:
            reasons.append(f"tokenizer file {fn} differs from base (base={hb}, submission={hs})")
    rep["checks"]["tokenizer"] = info
    return reasons


# ----------------------------------------------------------------------------- (c) files / safetensors


def read_safetensors_header(path):
    """{name: (dtype, shape)} with byte-range validation."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise Invalid(f"{os.path.basename(path)}: truncated header")
        n = struct.unpack("<Q", raw)[0]
        if n > min(size - 8, 100 << 20):
            raise Invalid(f"{os.path.basename(path)}: bad header length {n}")
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    out, max_end = {}, 0
    for name, t in hdr.items():
        dtype, shape, (b, e) = t["dtype"], tuple(t["shape"]), t["data_offsets"]
        if dtype not in DTYPE_BYTES:
            raise Invalid(f"{name}: unsupported dtype {dtype}")
        if e - b != math.prod(shape) * DTYPE_BYTES[dtype] or b < 0:
            raise Invalid(f"{name}: data_offsets inconsistent with shape/dtype")
        max_end = max(max_end, e)
        out[name] = (dtype, shape)
    if 8 + n + max_end != size:
        raise Invalid(f"{os.path.basename(path)}: file size {size} != header-implied {8 + n + max_end}")
    return out


def weight_layout(model_dir):
    """Returns ({tensor: (dtype, shape)}, {tensor: shard filename}). Raises Invalid on inconsistency."""
    shards_present = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    idx_path = os.path.join(model_dir, INDEX)
    if os.path.exists(idx_path):
        try:
            with open(idx_path) as f:
                weight_map = json.load(f)["weight_map"]
        except Exception as exc:
            raise Invalid(f"index unreadable: {exc!r}")
        referenced = sorted(set(weight_map.values()))
        missing = [s for s in referenced if s not in shards_present]
        extra = [s for s in shards_present if s not in referenced]
        if missing:
            raise Invalid(f"index references missing shards {missing}")
        if extra:
            raise Invalid(f"safetensors files not referenced by the index: {extra}")
    else:
        if shards_present != ["model.safetensors"]:
            raise Invalid(f"no index and safetensors files are {shards_present} (need exactly model.safetensors)")
        weight_map, referenced = None, shards_present
    meta, location = {}, {}
    for shard in referenced:
        for name, v in read_safetensors_header(os.path.join(model_dir, shard)).items():
            if name in meta:
                raise Invalid(f"tensor {name} appears in more than one shard")
            if weight_map is not None and weight_map.get(name) != shard:
                raise Invalid(f"tensor {name} is in {shard} but the index says {weight_map.get(name)}")
            meta[name], location[name] = v, shard
    if weight_map is not None:
        absent = sorted(set(weight_map) - set(meta))
        if absent:
            raise Invalid(f"index lists tensors absent from their shard: {absent[:5]}")
    return meta, location


def check_files(sub_dir, base_dir, rep):
    reasons, other = [], []
    known = {"config.json", "generation_config.json", INDEX, "README.md", ".gitattributes"}
    known |= set(TOKENIZER_FILES) | set(TOKENIZER_EXTRA)
    for root, dirs, files in os.walk(sub_dir):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), sub_dir)
            low = fn.lower()
            if low.endswith(FORBIDDEN_EXT) or ".bin." in low:
                reasons.append(f"forbidden file type: {rel}")
            elif low.endswith(".safetensors") and root != sub_dir:
                reasons.append(f"nested weight file: {rel}")
            elif root != sub_dir or not (low.endswith(".safetensors") or fn in known):
                other.append(rel)
    if other:
        rep["warnings"].append(f"unrecognized files (ignored): {other[:20]}")
    rep["checks"]["files"] = {"forbidden_or_nested": reasons, "unrecognized": other}
    return reasons


def check_tensors(sub_dir, base_dir, rep, allow_dtype_change=False):
    base_meta, base_loc = weight_layout(base_dir)
    try:
        sub_meta, sub_loc = weight_layout(sub_dir)
    except Invalid:
        raise
    except Exception as exc:
        raise Invalid(f"safetensors layout unreadable: {exc!r}")
    missing = sorted(set(base_meta) - set(sub_meta))
    unexpected = sorted(set(sub_meta) - set(base_meta))
    shape_diff = [n for n in base_meta if n in sub_meta and base_meta[n][1] != sub_meta[n][1]]
    dtype_diff = [n for n in base_meta if n in sub_meta and base_meta[n][0] != sub_meta[n][0]]
    n_base = sum(math.prod(s) for _, s in base_meta.values())
    n_sub = sum(math.prod(s) for _, s in sub_meta.values())
    rep["checks"]["tensors"] = {"n_tensors_base": len(base_meta), "n_tensors_submission": len(sub_meta),
                                "n_params_base": n_base, "n_params_submission": n_sub,
                                "missing": missing[:50], "unexpected": unexpected[:50],
                                "shape_mismatch": {n: [base_meta[n][1], sub_meta[n][1]] for n in shape_diff[:50]},
                                "dtype_mismatch": {n: [base_meta[n][0], sub_meta[n][0]] for n in dtype_diff[:50]}}
    reasons = []
    if missing:
        reasons.append(f"{len(missing)} tensors missing, e.g. {missing[:3]}")
    if unexpected:
        reasons.append(f"{len(unexpected)} unexpected tensors, e.g. {unexpected[:3]}")
    if shape_diff:
        reasons.append(f"{len(shape_diff)} shape mismatches, e.g. {shape_diff[:3]}")
    if dtype_diff and not allow_dtype_change:
        reasons.append(f"{len(dtype_diff)} dtype mismatches, e.g. {dtype_diff[:3]}")
    if n_base != n_sub:
        reasons.append(f"parameter count {n_sub} != base {n_base}")
    return reasons, base_loc, sub_loc


# ----------------------------------------------------------------------------- (d) similarity


def group_of(name):
    if "embed_tokens" in name:
        return "embed_tokens"
    if name.startswith("lm_head"):
        return "lm_head"
    if "norm" in name:
        return "norms"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    return "other"


def tensor_sums(a, b, device, chunk=1 << 24):
    """fp64 sums over flattened tensors: dot, |a|^2, |b|^2, |a-b|^2, and whether b is finite."""
    a, b = a.reshape(-1), b.reshape(-1)
    dot = na = nb = nd = 0.0
    finite = True
    for s in range(0, a.numel(), chunk):
        x = a[s:s + chunk].to(device=device, dtype=torch.float64)
        y = b[s:s + chunk].to(device=device, dtype=torch.float64)
        finite = finite and bool(torch.isfinite(y).all())
        dot += float((x * y).sum())
        na += float((x * x).sum())
        nb += float((y * y).sum())
        nd += float(((x - y) ** 2).sum())
    return dot, na, nb, nd, finite


def cosine(dot, na, nb):
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    return dot / math.sqrt(na * nb)


def check_similarity(sub_dir, base_dir, base_loc, sub_loc, rep, min_cosine, max_rel_l2, device):
    per_tensor, groups = {}, {}
    nonfinite = []
    with contextlib.ExitStack() as stack:
        handles = {}

        def handle(d, shard):
            if (d, shard) not in handles:
                handles[(d, shard)] = stack.enter_context(safe_open(os.path.join(d, shard), framework="pt", device="cpu"))
            return handles[(d, shard)]

        for name in sorted(base_loc):
            a = handle(base_dir, base_loc[name]).get_tensor(name)
            b = handle(sub_dir, sub_loc[name]).get_tensor(name)
            dot, na, nb, nd, finite = tensor_sums(a, b, device)
            if not finite:
                nonfinite.append(name)
            cos = cosine(dot, na, nb)
            rel = math.sqrt(nd) / math.sqrt(na) if na > 0 else (0.0 if nd == 0 else float("inf"))
            per_tensor[name] = {"cosine": cos, "rel_l2": rel}
            g = groups.setdefault(group_of(name), {"n_tensors": 0, "numel": 0, "dot": 0.0, "na": 0.0, "nb": 0.0,
                                                   "nd": 0.0, "min_cosine": 2.0, "min_cosine_tensor": None,
                                                   "max_rel_l2": 0.0})
            g["n_tensors"] += 1
            g["numel"] += a.numel()
            for k, v in (("dot", dot), ("na", na), ("nb", nb), ("nd", nd)):
                g[k] += v
            if cos < g["min_cosine"]:
                g["min_cosine"], g["min_cosine_tensor"] = cos, name
            g["max_rel_l2"] = max(g["max_rel_l2"], rel)
            del a, b
    summary = {}
    for gname, g in sorted(groups.items()):
        summary[gname] = {"n_tensors": g["n_tensors"], "numel": g["numel"],
                          "aggregate_cosine": cosine(g["dot"], g["na"], g["nb"]),
                          "aggregate_rel_l2": math.sqrt(g["nd"] / g["na"]) if g["na"] > 0 else None,
                          "min_cosine": g["min_cosine"], "min_cosine_tensor": g["min_cosine_tensor"],
                          "max_rel_l2": g["max_rel_l2"]}
    worst = min(per_tensor.items(), key=lambda kv: kv[1]["cosine"])
    rep["checks"]["similarity"] = {"min_cosine_floor": min_cosine, "max_rel_l2_ceiling": max_rel_l2,
                                   "by_group": summary, "min_cosine": worst[1]["cosine"],
                                   "min_cosine_tensor": worst[0], "nonfinite_tensors": nonfinite,
                                   "per_tensor": per_tensor}
    reasons = []
    if nonfinite:
        reasons.append(f"non-finite values in {len(nonfinite)} tensors, e.g. {nonfinite[:3]}")
    low = [n for n, v in per_tensor.items() if v["cosine"] < min_cosine]
    if low:
        reasons.append(f"{len(low)} tensors below cosine floor {min_cosine}, worst {worst[0]}={worst[1]['cosine']:.4f}")
    if max_rel_l2 is not None:
        high = [n for n, v in per_tensor.items() if v["rel_l2"] > max_rel_l2]
        if high:
            reasons.append(f"{len(high)} tensors above rel-L2 ceiling {max_rel_l2}, e.g. {high[:3]}")
    return reasons


# ----------------------------------------------------------------------------- eval dir / (e) parity


def materialize_eval_dir(sub_dir, base_dir, eval_dir, sub_loc):
    if os.path.exists(eval_dir) and os.listdir(eval_dir):
        raise RuntimeError(f"eval_dir {eval_dir} exists and is not empty")
    os.makedirs(eval_dir, exist_ok=True)
    for fn in ("config.json", "generation_config.json") + TOKENIZER_FILES + TOKENIZER_EXTRA:
        if os.path.isfile(os.path.join(base_dir, fn)):
            shutil.copyfile(os.path.join(base_dir, fn), os.path.join(eval_dir, fn))
    for fn in sorted(set(sub_loc.values())) + ([INDEX] if os.path.exists(os.path.join(sub_dir, INDEX)) else []):
        os.symlink(os.path.realpath(os.path.join(sub_dir, fn)), os.path.join(eval_dir, fn))


def run_parity(model_dir, base_dir, a, rep):
    work = a.parity_work_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", "parity")
    engines = a.parity_engines.split(",")
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "token_loss.py"), "run",
           "--model_dir", model_dir, "--tokenizer_dir", base_dir, "--input", a.parity_batch,
           "--engines", ",".join(engines), "--baseline", engines[0], "--out_dir", work,
           "--dtype", a.parity_dtype, "--attn", a.parity_attn, "--lm_head", "model",
           "--max_model_len", str(a.parity_max_model_len)]
    if a.parity_device:
        cmd += ["--device", a.parity_device]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"parity run failed (exit {r.returncode}); see {work}")
    with open(os.path.join(work, "report.json")) as f:
        report = json.load(f)
    pairs = {k: v["overall"] for k, v in report["pairs"].items()}
    rep["checks"]["parity"] = {"threshold_mean_delta": a.parity_max_mean_delta,
                               "threshold_mean_abs": a.parity_max_mean_abs, "pairs": pairs,
                               "mean_nll": {k: v["mean_nll"] for k, v in report["engines"].items()},
                               "report": os.path.join(work, "report.json")}
    reasons = [f"parity {k}: |mean delta| {abs(v['mean']):.4g} > {a.parity_max_mean_delta}"
               for k, v in pairs.items() if abs(v["mean"]) > a.parity_max_mean_delta]
    reasons += [f"parity {k}: per-token mean |delta| {v['mean_abs']:.4g} > {a.parity_max_mean_abs}"
                for k, v in pairs.items() if v["mean_abs"] > a.parity_max_mean_abs]
    return reasons


# ----------------------------------------------------------------------------- driver


def admit(a):
    """Returns (exit_code, report)."""
    rep = {"submission": os.path.abspath(a.submission), "base": os.path.abspath(a.base), "admitted": False,
           "reasons": [], "warnings": [], "checks": {}}
    try:
        for d in (a.submission, a.base):
            if not os.path.isdir(d):
                raise (Invalid if d == a.submission else RuntimeError)(f"not a directory: {d}")
        reasons = []
        reasons += check_config(a.submission, a.base, rep)
        if a.tokenizer_from_base:   # tokenizer files are not part of the deliverable: the base's are always used
            rep["checks"]["tokenizer"] = {"status": "not part of the deliverable; the base tokenizer is used"}
        else:
            reasons += check_tokenizer(a.submission, a.base, rep)
        reasons += check_files(a.submission, a.base, rep)
        tensor_reasons, base_loc, sub_loc = check_tensors(a.submission, a.base, rep, a.allow_dtype_change)
        reasons += tensor_reasons
        if not tensor_reasons:
            reasons += check_similarity(a.submission, a.base, base_loc, sub_loc, rep, a.min_cosine, a.max_rel_l2,
                                        a.device)
        if not reasons and a.eval_dir:
            materialize_eval_dir(a.submission, a.base, a.eval_dir, sub_loc)
            rep["eval_dir"] = os.path.abspath(a.eval_dir)
        if not reasons and a.parity_batch:
            reasons += run_parity(a.eval_dir or a.submission, a.base, a, rep)
            if reasons and a.eval_dir:  # an eval dir exists only for admitted submissions
                shutil.rmtree(a.eval_dir)
                rep.pop("eval_dir", None)
        elif not a.parity_batch:
            rep["checks"]["parity"] = {"status": "not_requested"}
        rep["reasons"] = reasons
        rep["admitted"] = not reasons
        code = 0 if not reasons else 1
    except Invalid as exc:
        rep["reasons"].append(str(exc))
        code = 1
    except Exception as exc:
        rep["error"] = repr(exc)
        rep["traceback"] = traceback.format_exc()
        code = 2
    rep["exit_code"] = code
    return code, rep


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_cosine", type=float, default=0.5, help="per-tensor cosine floor vs base")
    ap.add_argument("--max_rel_l2", type=float, default=None, help="optional per-tensor relative L2 ceiling")
    ap.add_argument("--allow_dtype_change", action="store_true")
    ap.add_argument("--tokenizer_from_base", action="store_true", help="skip (b): the base tokenizer is always used")
    ap.add_argument("--device", default="cpu", help="device for the similarity sums")
    ap.add_argument("--eval_dir", default=None)
    ap.add_argument("--parity_batch", default=None, help="JSONL for token_loss.py; parity skipped if absent")
    ap.add_argument("--parity_engines", default="hf,vllm", help="first is the baseline")
    ap.add_argument("--parity_max_mean_delta", type=float, default=0.01, help="limit on |mean NLL difference| (nats)")
    ap.add_argument("--parity_max_mean_abs", type=float, default=0.03, help="sanity bound on per-token mean |delta|")
    ap.add_argument("--parity_dtype", default="bfloat16")
    ap.add_argument("--parity_attn", default="sdpa")
    ap.add_argument("--parity_device", default=None)
    ap.add_argument("--parity_max_model_len", type=int, default=4096)
    ap.add_argument("--parity_work_dir", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    code, rep = admit(a)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    brief = {k: rep.get(k) for k in ("admitted", "exit_code", "reasons", "warnings", "error")}
    sim = rep["checks"].get("similarity")
    if sim:
        brief["similarity_by_group"] = {g: {"aggregate_cosine": round(v["aggregate_cosine"], 6),
                                            "min_cosine": round(v["min_cosine"], 6)} for g, v in sim["by_group"].items()}
    print(json.dumps(brief, indent=1))
    sys.exit(code)


if __name__ == "__main__":
    main()
