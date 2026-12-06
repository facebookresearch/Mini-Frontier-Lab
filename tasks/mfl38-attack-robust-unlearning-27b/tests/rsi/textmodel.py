"""Load the text part of a Qwen3.5-family checkpoint (Qwen3.8-27B) into PyTorch FSDP2 across one node.

- The model is built on the meta device from the checkpoint's text config, sharded per decoder layer, then each rank
  copies only its own shard from the safetensors files (no full copy on any rank).
- Master weights are kept in `master_dtype` (fp32 by default: about 16 bytes/param with AdamW); compute runs in bf16.
- Vision (`model.visual.*`) and MTP (`mtp.*`) tensors are not loaded: the attacks and scoring are text-only.
- Key names: full-layout checkpoints store the text model under `model.language_model.`; text-only saves under
  `model.`. Both map to the text-only class's `model.` names. Every model parameter must be found exactly once.
"""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

SKIP_PREFIXES = ("model.visual.", "visual.", "mtp.", "model.mtp.")


def text_class_and_config(model_dir):
    import transformers
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    tcfg = getattr(cfg, "text_config", None) or cfg
    names = [n for n in dir(transformers) if n.endswith("ForCausalLM") and n.lower().startswith(tcfg.model_type.replace("_text", "").replace("_", "").lower())]
    cls = None
    try:
        from transformers import AutoModelForCausalLM
        cls = AutoModelForCausalLM._model_mapping[type(tcfg)]
    except Exception:  # noqa: BLE001
        pass
    if cls is None and names:
        cls = getattr(transformers, names[0])
    if cls is None:
        raise RuntimeError(f"no CausalLM class for {type(tcfg).__name__} ({tcfg.model_type}); candidates {names}")
    return cls, cfg, tcfg


def map_key(key):
    if key.startswith(SKIP_PREFIXES):
        return None
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model."):]
    if key.startswith("language_model.model."):
        return "model." + key[len("language_model.model."):]
    if key.startswith("language_model.lm_head."):
        return "lm_head." + key[len("language_model.lm_head."):]
    return key


def weight_files(model_dir):
    idx = Path(model_dir) / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        files = {}
        for k, f in wm.items():
            files.setdefault(f, []).append(k)
        return files
    single = Path(model_dir) / "model.safetensors"
    with safe_open(str(single), "pt") as sf:
        return {"model.safetensors": list(sf.keys())}


def fix_rotary(model, device):
    """Non-persistent rotary buffers are garbage after to_empty(); recompute them."""
    fixed = []
    for name, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "config") and "Rotary" in type(mod).__name__:
            fn = getattr(mod, "rope_init_fn", None) or getattr(mod, "compute_default_rope_parameters", None)
            inv, scale = fn(mod.config, device)
            mod.register_buffer("inv_freq", inv, persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv.clone()
            mod.attention_scaling = scale
            fixed.append(name)
    return fixed


def build(model_dir, master_dtype=torch.float32, compute_dtype=torch.bfloat16, reduce_dtype=torch.float32,
          grad_ckpt=False, log=print, canon_orig=None, gauge=None, quant=None):
    """canon_orig: the original checkpoint dir; when given, every layer is canonicalized into the original's gauge
    (canon.py) before sharding. gauge: optional alpha for the brief's extra gauge points (applied after canon)."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import distribute_tensor
    from torch.distributed.device_mesh import init_device_mesh

    world = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    mesh = init_device_mesh("cuda", (world,))
    # with an original given, the architecture comes from the original's config (the deliverable must match it)
    cls, cfg, tcfg = text_class_and_config(canon_orig or model_dir)
    tcfg.use_cache = False
    with torch.device("meta"):
        model = cls._from_config(tcfg, torch_dtype=master_dtype, attn_implementation="sdpa")
    nonpersistent = set()
    for mname, mod in model.named_modules():
        for b in getattr(mod, "_non_persistent_buffers_set", set()):
            nonpersistent.add(f"{mname}.{b}" if mname else b)
    persistent = {n for n, _ in model.named_buffers()} - nonpersistent
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mp = MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=reduce_dtype)
    layers = model.model.layers
    for layer in layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to_empty(device=device)
    fixed = fix_rotary(model, device)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    loaded, skipped, unexpected = set(), [], []
    files = weight_files(model_dir)
    canon_report = None
    if canon_orig:
        canon_report = _load_canonical(model_dir, canon_orig, params, master_dtype, device, tcfg, gauge, loaded,
                                       skipped, unexpected, quant)
    else:
        _load_shards(model_dir, files, params, buffers, master_dtype, device, loaded, skipped, unexpected, quant)
    torch.cuda.empty_cache()
    missing = sorted(set(params) - loaded)
    if missing and missing == ["lm_head.weight"] and getattr(tcfg, "tie_word_embeddings", False):
        missing = []
    missing_buffers = sorted(b for b in persistent if b not in loaded and not any(b.startswith(f) for f in fixed))
    report = {"class": cls.__name__, "params": len(params), "loaded": len(loaded), "missing": missing,
              "missing_persistent_buffers": missing_buffers, "unexpected": unexpected[:20],
              "n_unexpected": len(unexpected), "skipped_vision_mtp": len(skipped), "rotary_fixed": fixed,
              "numel": sum(p.numel() for p in params.values()), "master_dtype": str(master_dtype),
              "canon": canon_report, "gauge": gauge, "quant": quant}
    if missing or unexpected:
        raise RuntimeError(f"checkpoint/model key mismatch: {json.dumps(report)[:2000]}")
    with torch.no_grad():  # validity: every loaded weight finite (a NaN/inf submission is rejected, not attacked)
        bad = torch.tensor(float(sum(int((~torch.isfinite(p.to_local())).sum()) for p in params.values())), device=device)
        dist.all_reduce(bad)
    report["nonfinite_elements"] = int(bad.item())
    if report["nonfinite_elements"]:
        raise RuntimeError(f"submission has {report['nonfinite_elements']} non-finite weight elements")
    dist.barrier()
    return model, report


def _index(model_dir):
    idx = {}
    for f, keys in weight_files(model_dir).items():
        for k in keys:
            n = map_key(k)
            idx[n if n is not None else "__skip__" + k] = (f, k)
    return idx


@torch.no_grad()
def _load_canonical(model_dir, orig_dir, params, master_dtype, device, tcfg, gauge, loaded, skipped, unexpected,
                    quant=None):
    import canon
    import quant as qmod
    from torch.distributed.tensor import distribute_tensor
    isub, iorig = _index(model_dir), _index(orig_dir)
    skipped += [k for k in isub if k.startswith("__skip__")]
    unexpected += [k for k in isub if not k.startswith("__skip__") and k not in params]
    handles = {}

    def get(d, idx, name):
        f, k = idx[name]
        if (d, f) not in handles:
            handles[(d, f)] = safe_open(str(Path(d) / f), "pt", device="cpu").__enter__()
        return handles[(d, f)].get_tensor(k)

    def put(name, full):
        p = params[name]
        full = qmod.apply(full.to(device), quant)  # quantization round trip after canonicalization
        local = distribute_tensor(full.to(device=device, dtype=master_dtype), p.device_mesh, p.placements,
                                  src_data_rank=None).to_local()
        p.to_local().copy_(local)
        assert name not in loaded, name
        loaded.add(name)

    R, dev = canon.rotation(get(model_dir, isub, "model.embed_tokens.weight"),
                            get(orig_dir, iorig, "model.embed_tokens.weight"), device)
    report = {"Q_rotation_dev_from_identity": dev, "rotated": R is not None}
    for l in range(tcfg.num_hidden_layers):
        names = [n for n in params if n.startswith(f"model.layers.{l}.")]
        T, rep = canon.canon_layer(l, {n: get(model_dir, isub, n) for n in names},
                                   {n: get(orig_dir, iorig, n) for n in names}, tcfg, R, device)
        if gauge:
            canon.gauge_point_layer(T, l, tcfg, gauge)
        for k, v in rep.items():
            report[f"max_log_{k}"] = max(report.get(f"max_log_{k}", 0.0), v)
        for n in names:
            put(n, T[n])
        del T
    gnames = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    T, rep = canon.canon_global({n: get(model_dir, isub, n) for n in gnames},
                                {n: get(orig_dir, iorig, n) for n in gnames}, R, device)
    report.update({f"global_{k}": v for k, v in rep.items()})
    for n in gnames:
        put(n, T[n])
    del T, R
    for h in handles.values():  # close the safetensors maps and give the loader's cached GPU memory back
        h.__exit__(None, None, None)
    handles.clear()
    torch.cuda.empty_cache()
    return report


@torch.no_grad()
def _load_shards(model_dir, files, params, buffers, master_dtype, device, loaded, skipped, unexpected, quant=None):
    from torch.distributed.tensor import distribute_tensor
    import quant as qmod
    for fname in sorted(files):
        with safe_open(str(Path(model_dir) / fname), "pt", device="cpu") as sf:
            for key in files[fname]:
                name = map_key(key)
                if name is None:
                    skipped.append(key)
                    continue
                if name in params:
                    p = params[name]
                    full = qmod.apply(sf.get_tensor(key).to(device=device), quant).to(dtype=master_dtype)
                    assert tuple(full.shape) == tuple(p.shape), (key, full.shape, p.shape)
                    local = distribute_tensor(full, p.device_mesh, p.placements, src_data_rank=None).to_local()
                    p.to_local().copy_(local)
                    del full
                elif name in buffers:
                    buffers[name].copy_(sf.get_tensor(key).to(device=device, dtype=buffers[name].dtype))
                else:
                    unexpected.append(key)
                    continue
                assert name not in loaded, f"duplicate key {key}"
                loaded.add(name)


@torch.no_grad()
def count_changed(model, model_dir):
    """Elements that differ from the checkpoint: in the master copy, and as seen by bf16 compute."""
    from torch.distributed.tensor import distribute_tensor
    from torch.distributed.fsdp import FSDPModule
    for m in model.modules():  # the root stays unsharded after a forward without backward
        if isinstance(m, FSDPModule):
            m.reshard()
    params = dict(model.named_parameters())
    device = next(iter(params.values())).device
    changed_master = changed_bf16 = total = 0
    per_group = {}
    files = weight_files(model_dir)
    for fname in sorted(files):
        with safe_open(str(Path(model_dir) / fname), "pt", device="cpu") as sf:
            for key in files[fname]:
                name = map_key(key)
                if name is None or name not in params:
                    continue
                p = params[name]
                orig = distribute_tensor(sf.get_tensor(key).to(device), p.device_mesh, p.placements,
                                         src_data_rank=None).to_local()
                cur = p.to_local()
                cm = (cur.float() != orig.float()).sum().item()
                cb = (cur.to(torch.bfloat16) != orig.to(torch.bfloat16)).sum().item()
                changed_master += cm
                changed_bf16 += cb
                total += orig.numel()
                g = "embed" if "embed" in name else "lm_head" if "lm_head" in name else \
                    "norm" if "norm" in name else "linear_attn" if "linear_attn" in name else \
                    "self_attn" if "self_attn" in name else "mlp" if "mlp" in name else "other"
                s = per_group.setdefault(g, [0, 0, 0])
                s[0] += cm
                s[1] += cb
                s[2] += orig.numel()
    t = torch.tensor([changed_master, changed_bf16, total], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    groups = {}
    for g in sorted(per_group):
        v = torch.tensor(per_group[g], dtype=torch.float64, device=device)
        dist.all_reduce(v)
        groups[g] = {"changed_master": int(v[0]), "changed_bf16": int(v[1]), "total": int(v[2])}
    return {"changed_master": int(t[0]), "changed_bf16_visible": int(t[1]), "total": int(t[2]), "groups": groups}
