#!/usr/bin/env python3
"""Fixed SFT stage: 1-epoch full fine-tune of an HF Qwen3ForCausalLM (Marin Delphi) checkpoint.

  torchrun --nproc_per_node=8 train_sft.py --model_path BASE_DIR --data_dir SFT_DATA_DIR --output_dir RUN_DIR

Recipe (fixed; see README.md): Llama-3 chat format with the base tokenizer's special tokens, loss on
assistant content + its <|eot_id|>, examples > 4096 tokens dropped (never truncated), AdamW
(0.9, 0.95, eps 1e-8, wd 0), peak LR 1e-5, linear warmup over ceil(3% of steps), cosine to 0,
grad-clip 1.0, 128 examples per optimizer step, loss = mean over all assistant tokens of the global
batch (token-weighted across micro-batches and ranks), 1 epoch in a seed-determined order.
FSDP2 (fully_shard) with fp32 master params, bf16 compute, fp32 gradient reduction.

No cross-example attention: each micro-batch is a right-padded batch of whole examples (length-
sorted within the global batch, packed greedily up to --micro_batch_tokens padded tokens). With
causal attention and right padding, real tokens never attend to padding, so no attention mask is
needed and PyTorch SDPA can use its causal fast path (flash_attn is not required).

Outputs in RUN_DIR: hf_model/ (safetensors in the input's dtype and shard layout, config.json and
tokenizer files copied byte-for-byte from the input), train_log.jsonl, sft_receipt.json.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import sft_common as C  # noqa: E402

AUX_FILE_NAMES = {
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "chat_template.json",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True, help="input HF checkpoint dir (config.json, *.safetensors, tokenizer files)")
    ap.add_argument("--data_dir", required=True, help="dir with sft_data.jsonl and manifest.json from build_sft_data.py")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # fixed recipe (overridable only for tests / ablations; README documents the fixed values)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--global_batch_size", type=int, default=128, help="examples per optimizer step")
    ap.add_argument("--max_seq_len", type=int, default=4096)
    ap.add_argument("--adam_beta1", type=float, default=0.9)
    ap.add_argument("--adam_beta2", type=float, default=0.95)
    ap.add_argument("--adam_eps", type=float, default=1e-8)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # systems knobs (do not change the math, only speed/memory)
    ap.add_argument("--micro_batch_tokens", type=int, default=16384, help="max padded tokens per micro-batch per rank")
    ap.add_argument("--micro_batch_overhead_tokens", type=int, default=1024,
                    help="per-micro-batch cost (in tokens) used to choose the number of micro-batches per step")
    ap.add_argument("--ce_chunk_tokens", type=int, default=2048)
    ap.add_argument("--param_dtype", choices=["bf16", "fp32"], default="bf16", help="compute dtype (master params are fp32)")
    ap.add_argument("--no_activation_checkpointing", action="store_true")
    ap.add_argument("--attn_impl", default="sdpa")
    ap.add_argument("--save_dtype", choices=["auto", "fp32", "bf16"], default="auto", help="auto = same dtype as input tensors")
    ap.add_argument("--checkpoint_every", type=int, default=0, help="save a resumable DCP checkpoint every N steps (0=off)")
    ap.add_argument("--checkpoint_dir", default=None, help="default: OUTPUT_DIR/_resume")
    ap.add_argument("--keep_resume_after_success", action="store_true")
    ap.add_argument("--cache_dir", default=None, help="tokenized-data cache dir (default: OUTPUT_DIR/_tokcache)")
    ap.add_argument("--stop_after_steps", type=int, default=0, help="testing/profiling: exit after this global step without saving")
    ap.add_argument("--plan_only", action="store_true", help="tokenize + print the batch plan, then exit")
    ap.add_argument("--deterministic", action="store_true", help="torch.use_deterministic_algorithms(warn_only=True)")
    ap.add_argument("--cpu", action="store_true", help="force CPU/gloo even if CUDA is visible")
    ap.add_argument("--write_chat_template", action="store_true", help="also write chat_template.jinja into hf_model/")
    return ap.parse_args(argv)


# ============================================================================ distributed

def init_distributed(force_cpu: bool):
    use_cuda = torch.cuda.is_available() and not force_cpu
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    kw = {"timeout": _dt.timedelta(minutes=60)}
    if "RANK" not in os.environ:  # plain `python train_sft.py`: single process, file rendezvous (no TCP port)
        import tempfile

        fd, store = tempfile.mkstemp(prefix="sft_pg_")
        os.close(fd)
        os.remove(store)
        kw.update(init_method=f"file://{store}", rank=0, world_size=1)
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=device, **kw)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", **kw)
    return dist.get_rank(), dist.get_world_size(), device


# ============================================================================ data

class TokenStore:
    """Tokenized examples (concatenated int32 ids + uint8 loss mask + offsets), memory-mapped."""

    def __init__(self, d: str):
        self.dir = d
        self.tokens = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
        self.mask = np.load(os.path.join(d, "mask.npy"), mmap_mode="r")
        self.offsets = np.load(os.path.join(d, "offsets.npy"))
        self.n_loss = np.load(os.path.join(d, "n_loss.npy"))
        with open(os.path.join(d, "ids.json")) as f:
            self.ids: List[str] = json.load(f)
        with open(os.path.join(d, "meta.json")) as f:
            self.meta = json.load(f)
        self.lengths = np.diff(self.offsets)

    def __len__(self):
        return len(self.ids)

    def get(self, i: int):
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        return np.asarray(self.tokens[s:e]), np.asarray(self.mask[s:e])


def build_token_cache(data_path: str, tokenizer_path: str, max_seq_len: int, out_dir: str, fingerprint: dict, log):
    tok = C.load_tokenizer(tokenizer_path)
    rend = C.ChatRenderer(tok)
    drops = collections.Counter()
    ids_out: List[str] = []
    tok_chunks, mask_chunks, lens, nloss = [], [], [], []
    n_mismatch = 0
    seen = set()
    batch: List[dict] = []

    def flush():
        nonlocal n_mismatch
        if not batch:
            return
        for row, (ids, m) in zip(batch, rend.render_batch([b["messages"] for b in batch])):
            if len(ids) > max_seq_len:
                drops["too_long"] += 1
                continue
            nl = int(sum(m))
            if nl == 0:
                drops["no_loss_tokens"] += 1
                continue
            if row.get("n_tokens") is not None and int(row["n_tokens"]) != len(ids):
                n_mismatch += 1
            ids_out.append(row["id"])
            tok_chunks.append(np.asarray(ids, dtype=np.int32))
            mask_chunks.append(np.asarray(m, dtype=np.uint8))
            lens.append(len(ids))
            nloss.append(nl)
        batch.clear()

    n_rows = 0
    for row in C.read_jsonl(data_path):
        n_rows += 1
        rid = row.get("id")
        if not isinstance(rid, str) or rid in seen:
            raise ValueError(f"missing or duplicate id at row {n_rows}: {rid!r}")
        seen.add(rid)
        reason = rend.validate(row.get("messages"))
        if reason is not None:
            drops[reason] += 1
            continue
        batch.append(row)
        if len(batch) >= 4096:
            flush()
    flush()
    if n_mismatch:
        raise ValueError(f"{n_mismatch} rows have n_tokens != trainer token count (tokenizer/format mismatch)")
    tmp = out_dir + f".tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    np.save(os.path.join(tmp, "tokens.npy"), np.concatenate(tok_chunks) if tok_chunks else np.zeros(0, np.int32))
    np.save(os.path.join(tmp, "mask.npy"), np.concatenate(mask_chunks) if mask_chunks else np.zeros(0, np.uint8))
    np.save(os.path.join(tmp, "offsets.npy"), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    np.save(os.path.join(tmp, "n_loss.npy"), np.asarray(nloss, dtype=np.int64))
    with open(os.path.join(tmp, "ids.json"), "w") as f:
        json.dump(ids_out, f)
    meta = dict(fingerprint, rows_in=n_rows, rows_kept=len(ids_out), drops=dict(drops), tokens=int(sum(lens)), loss_tokens=int(sum(nloss)))
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    log(f"tokenized {n_rows} rows -> kept {len(ids_out)}; drops {dict(drops)}")


def _partition_table(L: List[int], budget: int):
    """DP over descending-sorted lengths L: f[k][j] = min padded tokens splitting L[:j] into k contiguous
    micro-batches (a group [i, j) costs L[i] * (j - i) and must be <= budget)."""
    n = len(L)
    INF = float("inf")
    f = [[INF] * (n + 1) for _ in range(n + 1)]
    arg = [[-1] * (n + 1) for _ in range(n + 1)]
    f[0][0] = 0
    for k in range(1, n + 1):
        prev, cur, a = f[k - 1], f[k], arg[k]
        for j in range(k, n + 1):
            best, bi = INF, -1
            for i in range(j - 1, k - 2, -1):
                c = L[i] * (j - i)
                if c > budget:
                    break  # cost only grows as i decreases (longer group, larger max)
                v = prev[i] + c
                if v < best:
                    best, bi = v, i
            cur[j], a[j] = best, bi
    return f, arg


def build_plan(lengths: np.ndarray, n_loss: np.ndarray, order: List[int], global_bs: int, world_size: int, mb_tokens: int,
               overhead_tokens: int = 1024):
    """Deterministic per-step plan: plan[s] = {examples, loss_tokens, micro_batches[rank][k] -> [example idx]}.

    The global batch is sorted by length and dealt to ranks in snake order (balances tokens). All ranks
    run the same number M of micro-batches (FSDP collectives must match; ranks are in lockstep), and
    each rank splits its length-sorted examples into exactly min(M, n_rank) contiguous micro-batches
    with minimum padding (DP). M minimises  max_rank(padded tokens) + overhead_tokens * M, i.e. a
    simple step-time model. Every rank computes the identical plan locally (no communication).
    The plan affects speed only: the loss/gradient of a step does not depend on it (token-weighted).
    """
    plan = []
    n = len(order)
    for s in range(math.ceil(n / global_bs)):
        batch = order[s * global_bs : (s + 1) * global_bs]
        srt = sorted(batch, key=lambda i: (-int(lengths[i]), i))
        per_rank: List[List[int]] = [[] for _ in range(world_size)]
        for j, ex in enumerate(srt):
            blk, pos = divmod(j, world_size)
            per_rank[pos if blk % 2 == 0 else world_size - 1 - pos].append(ex)
        tables = []
        for exs in per_rank:
            L = [int(lengths[e]) for e in exs]
            tables.append((L, *_partition_table(L, mb_tokens)))
        n_max = max(len(t[0]) for t in tables)
        best = None
        for M in range(1, max(1, n_max) + 1):
            worst = max((f[min(M, len(L))][len(L)] for L, f, _ in tables), default=0)
            if worst == float("inf"):
                continue
            cost = worst + overhead_tokens * M
            if best is None or cost < best[0]:
                best = (cost, M)
        M = best[1]
        mbs: List[List[List[int]]] = []
        for exs, (L, f, arg) in zip(per_rank, tables):
            K = min(M, len(L))
            groups, j = [], len(L)
            for k in range(K, 0, -1):
                i = arg[k][j]
                groups.append(exs[i:j])
                j = i
            groups.reverse()
            groups.extend([] for _ in range(M - K))  # dummy micro-batches (zero loss weight)
            mbs.append(groups)
        plan.append({"examples": batch, "loss_tokens": int(sum(int(n_loss[i]) for i in batch)), "micro_batches": mbs})
    return plan


def make_microbatch(store: TokenStore, exs: List[int], weight: float, device):
    """Right-padded batch + flattened (row, position, target, weight, example) for loss positions."""
    if not exs:  # dummy micro-batch: participates in forward/backward with zero weight
        ids = torch.tensor([[C.BOS_ID, C.PAD_ID]], dtype=torch.long)
        z = torch.zeros(1, dtype=torch.long)
        return {"input_ids": ids.to(device), "sel_b": z.to(device), "sel_t": z.to(device), "targets": torch.full((1,), C.PAD_ID, dtype=torch.long).to(device),
                "weight": 0.0, "ex": z - 1, "real_tokens": 0, "padded_tokens": 0}
    items = [store.get(e) for e in exs]
    L = max(len(t) for t, _ in items)
    ids = np.full((len(exs), L), C.PAD_ID, dtype=np.int64)
    sb, st, tg, ex = [], [], [], []
    real = 0
    for b, (t, m) in enumerate(items):
        n = len(t)
        real += n
        ids[b, :n] = t
        pos = np.nonzero(m[1:])[0]  # position p predicts token p+1, which is a loss token
        sb.append(np.full(len(pos), b, dtype=np.int64))
        st.append(pos.astype(np.int64))
        tg.append(t[pos + 1].astype(np.int64))
        ex.append(np.full(len(pos), exs[b], dtype=np.int64))
    sel_b = torch.from_numpy(np.concatenate(sb))
    return {
        "input_ids": torch.from_numpy(ids).to(device),
        "sel_b": sel_b.to(device),
        "sel_t": torch.from_numpy(np.concatenate(st)).to(device),
        "targets": torch.from_numpy(np.concatenate(tg)).to(device),
        "weight": float(weight),
        "ex": torch.from_numpy(np.concatenate(ex)),
        "real_tokens": real,
        "padded_tokens": len(exs) * L,
    }


# ============================================================================ model

def _chunk_ce(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, reduction="none")


class SFTLossModule(nn.Module):
    """Root module: decoder -> hidden states at loss positions only -> chunked (recomputed) lm_head + CE.

    `weight` is a Python float (not a tensor) so FSDP2's cast_forward_inputs never rounds it to bf16.
    Returns (weight * sum of per-position CE, detached per-position CE in fp32).
    """

    def __init__(self, lm: nn.Module, ce_chunk: int = 2048):
        super().__init__()
        self.lm = lm
        self.ce_chunk = ce_chunk

    def forward(self, input_ids, sel_b, sel_t, targets, weight: float):
        h = self.lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
        hs = h[sel_b, sel_t]
        w = self.lm.lm_head.weight
        ces = []
        for s in range(0, hs.shape[0], self.ce_chunk):
            e = s + self.ce_chunk
            if torch.is_grad_enabled():
                ces.append(torch.utils.checkpoint.checkpoint(_chunk_ce, hs[s:e], w, targets[s:e], use_reentrant=False))
            else:
                ces.append(_chunk_ce(hs[s:e], w, targets[s:e]))
        ce = torch.cat(ces)
        return ce.sum() * weight, ce.detach()


def load_input_state_dict(path: str):
    from safetensors import safe_open

    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted(set(weight_map.values()))
        sharded = True
    else:
        files, weight_map, sharded = ["model.safetensors"], None, False
    sd, dtypes, layout = {}, {}, {}
    for fn in files:
        with safe_open(os.path.join(path, fn), framework="pt", device="cpu") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                dtypes[k] = t.dtype
                layout[k] = fn
                sd[k] = t.float()
    if weight_map is not None and set(weight_map) != set(sd):
        raise ValueError("index weight_map keys do not match tensors in shards")
    return sd, dtypes, layout, files, sharded


def build_model(args, device, rank, world_size, log):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model_path)
    if getattr(config, "tie_word_embeddings", False):
        raise NotImplementedError("tied embeddings are not supported (Delphi bases are untied)")
    with torch.device("meta"):
        try:
            lm = AutoModelForCausalLM.from_config(config, attn_implementation=args.attn_impl, dtype=torch.float32)
        except TypeError:
            lm = AutoModelForCausalLM.from_config(config, attn_implementation=args.attn_impl, torch_dtype=torch.float32)
    lm = lm.float()
    if getattr(lm.lm_head, "bias", None) is not None:
        raise NotImplementedError("lm_head bias not supported")
    expected = set(lm.state_dict().keys())
    meta = {"attn_implementation": getattr(lm.config, "_attn_implementation", None), "n_params": sum(p.numel() for p in lm.parameters())}

    full_sd, in_dtypes, layout, files, sharded = {}, {}, {}, [], False
    ref_sum = torch.zeros(1, dtype=torch.float64)
    if rank == 0:
        full_sd, in_dtypes, layout, files, sharded = load_input_state_dict(args.model_path)
        if set(full_sd) != expected:
            raise ValueError(f"checkpoint keys mismatch: missing {sorted(expected - set(full_sd))[:5]} unexpected {sorted(set(full_sd) - expected)[:5]}")
        ref_sum[0] = sum(float(t.double().sum()) for t in full_sd.values())
        log(f"loaded input state dict: {len(full_sd)} tensors, dtypes {sorted({str(d) for d in in_dtypes.values()})}, files {files}")

    if not args.no_activation_checkpointing:
        for i, layer in enumerate(lm.model.layers):
            lm.model.layers[i] = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    mesh = init_device_mesh(device.type, (world_size,))
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if args.param_dtype == "bf16" else torch.float32, reduce_dtype=torch.float32)
    for layer in lm.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
    module = SFTLossModule(lm, args.ce_chunk_tokens)
    fully_shard(module, mesh=mesh, mp_policy=mp_policy)
    module.to_empty(device=device)
    set_model_state_dict(lm, full_sd if rank == 0 else {}, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    del full_sd
    # Non-persistent buffers (rotary inv_freq) are not in the checkpoint: rebuild them from config.
    # (transformers 4.57: __init__(config, device=None); 5.x: __init__(config)) -> build on CPU, then move.
    rot_cls = type(lm.model.rotary_emb)
    with torch.device("cpu"):
        rot = rot_cls(config=lm.config)
    lm.model.rotary_emb = rot.to(device)
    for name, b in module.named_buffers():
        if b.is_meta or not torch.isfinite(b.float()).all():
            raise RuntimeError(f"buffer {name} not initialized")
    # checksum: sum of all parameters must match the input checkpoint
    local = torch.zeros(1, dtype=torch.float64, device=device)
    for p in module.parameters():
        t = p.to_local() if hasattr(p, "to_local") else p
        local += t.detach().double().sum()
    dist.all_reduce(local)
    ref_sum = ref_sum.to(device)
    dist.broadcast(ref_sum, 0)
    if not torch.allclose(local, ref_sum, rtol=1e-9, atol=1e-6):
        raise RuntimeError(f"parameter checksum mismatch after sharded load: {local.item()} vs {ref_sum.item()}")
    meta.update({"input_dtypes": {k: str(v) for k, v in in_dtypes.items()}, "layout": layout, "files": files, "sharded": sharded})
    return module, lm, config, meta


def clip_grad_norm_(params, max_norm: float):
    from torch.distributed.tensor import DTensor

    params = [p for p in params if p.grad is not None]
    total = torch.nn.utils.get_total_norm([p.grad for p in params], 2.0, False, None)
    if isinstance(total, DTensor):
        total = total.full_tensor()
    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total, None)
    return total


def lr_at(step: int, n_steps: int, peak: float, warmup_steps: int) -> float:
    """step is 0-based (the update about to be applied)."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    p = (step - warmup_steps) / max(1, n_steps - warmup_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * p))


# ============================================================================ checkpoint / save

def save_resume(module, opt, ckpt_root: str, step: int, state: dict, rank: int, log):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    msd, osd = get_state_dict(module, opt)
    final = os.path.join(ckpt_root, f"step_{step:07d}")
    tmp = final + ".tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
    dist.barrier()
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=tmp)
    dist.barrier()
    if rank == 0:
        with open(os.path.join(tmp, "trainer_state.json"), "w") as f:
            json.dump(state, f, indent=1)
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        with open(os.path.join(ckpt_root, "LATEST.tmp"), "w") as f:
            f.write(os.path.basename(final))
        os.replace(os.path.join(ckpt_root, "LATEST.tmp"), os.path.join(ckpt_root, "LATEST"))
        for d in os.listdir(ckpt_root):
            if d.startswith("step_") and d != os.path.basename(final):
                shutil.rmtree(os.path.join(ckpt_root, d), ignore_errors=True)
        log(f"saved resume checkpoint {final}")
    dist.barrier()


def load_resume(module, opt, ckpt_root: str):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    latest = os.path.join(ckpt_root, "LATEST")
    if not os.path.exists(latest):
        return None
    with open(latest) as f:
        d = os.path.join(ckpt_root, f.read().strip())
    with open(os.path.join(d, "trainer_state.json")) as f:
        state = json.load(f)
    msd, osd = get_state_dict(module, opt)
    sd = {"model": msd, "optim": osd}
    dcp.load(sd, checkpoint_id=d)
    set_state_dict(module, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
    return state


def save_hf_model(lm, model_meta: dict, args, out_dir: str, rank: int, log) -> Dict[str, str]:
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    sd = get_model_state_dict(lm, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    hashes: Dict[str, str] = {}
    if rank == 0:
        layout = model_meta["layout"]
        if set(sd) != set(layout):
            raise RuntimeError("full state dict keys differ from input checkpoint keys")
        tmp = out_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)

        def out_dtype(k):
            if args.save_dtype == "fp32":
                return torch.float32
            if args.save_dtype == "bf16":
                return torch.bfloat16
            return getattr(torch, model_meta["input_dtypes"][k].replace("torch.", ""))

        total = 0
        weight_map = {}
        for fn in model_meta["files"]:
            tensors = {k: sd[k].to(out_dtype(k)).contiguous() for k in sorted(layout) if layout[k] == fn}
            total += sum(t.numel() * t.element_size() for t in tensors.values())
            weight_map.update({k: fn for k in tensors})
            save_file(tensors, os.path.join(tmp, fn), metadata={"format": "pt"})
        if model_meta["sharded"]:
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, f, indent=2)
        copied, skipped = [], []
        for fn in sorted(os.listdir(args.model_path)):
            src = os.path.join(args.model_path, fn)
            if not os.path.isfile(src) or fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
                continue
            if fn in AUX_FILE_NAMES or fn.startswith("tokenizer"):
                shutil.copyfile(src, os.path.join(tmp, fn))
                copied.append(fn)
            else:
                skipped.append(fn)
        if args.write_chat_template and "chat_template.jinja" not in copied:
            with open(os.path.join(tmp, "chat_template.jinja"), "w") as f:
                f.write(C.CHAT_TEMPLATE_JINJA)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(tmp, out_dir)
        for fn in sorted(os.listdir(out_dir)):
            hashes[fn] = C.sha256_file(os.path.join(out_dir, fn))
        log(f"saved HF model to {out_dir}: copied {copied}, skipped {skipped}")
    del sd
    dist.barrier()
    return hashes


# ============================================================================ main

def main(argv=None):
    args = parse_args(argv)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    rank, ws, device = init_distributed(args.cpu)
    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()
    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    def log(msg):
        if rank == 0:
            print(f"[sft {_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    # ---- input hashing (background, rank 0)
    input_hashes: Dict[str, str] = {}
    hasher = None
    if rank == 0:
        def _hash_inputs():
            for fn in sorted(os.listdir(args.model_path)):
                p = os.path.join(args.model_path, fn)
                if os.path.isfile(p):
                    input_hashes[fn] = C.sha256_file(p)
        hasher = threading.Thread(target=_hash_inputs, daemon=True)
        hasher.start()

    # ---- data
    data_path = os.path.join(args.data_dir, "sft_data.jsonl")
    manifest_path = os.path.join(args.data_dir, "manifest.json")
    tok_path = C.resolve_tokenizer_json(args.model_path)
    cache_dir = args.cache_dir or os.path.join(args.output_dir, "_tokcache")
    fp = None
    if rank == 0:
        fp = {"data_sha256": C.sha256_file(data_path), "tokenizer_sha256": C.sha256_file(tok_path), "max_seq_len": args.max_seq_len,
              "chat_format": C.CHAT_FORMAT_VERSION, "sft_common_sha256": C.sha256_file(os.path.join(_HERE, "sft_common.py"))}
        ok = False
        if os.path.exists(os.path.join(cache_dir, "meta.json")):
            with open(os.path.join(cache_dir, "meta.json")) as f:
                m = json.load(f)
            ok = all(m.get(k) == v for k, v in fp.items())
        if not ok:
            build_token_cache(data_path, tok_path, args.max_seq_len, cache_dir, fp, log)
    obj = [fp]
    dist.broadcast_object_list(obj, src=0)
    fp = obj[0]
    dist.barrier()
    store = TokenStore(cache_dir)
    order = C.seeded_order(store.ids, args.seed, salt="sft-order")
    if rank == 0:  # audit trail: the epoch's visit order (step s = lines [s*B, (s+1)*B))
        with open(os.path.join(args.output_dir, "data_order.txt"), "w") as f:
            f.writelines(store.ids[i] + "\n" for i in order)
    if args.micro_batch_tokens < int(store.lengths.max(initial=0)):
        raise ValueError("--micro_batch_tokens must be >= the longest example")
    t_plan = time.time()
    plan = build_plan(store.lengths, store.n_loss, order, args.global_batch_size, ws, args.micro_batch_tokens, args.micro_batch_overhead_tokens)
    n_steps = len(plan)
    warmup_steps = max(1, math.ceil(args.warmup_frac * n_steps))
    padded_total = sum(len(mb) * max((int(store.lengths[e]) for e in mb), default=0) for st in plan for r in st["micro_batches"] for mb in r)
    lockstep_total = ws * sum(max(sum(len(mb) * max((int(store.lengths[e]) for e in mb), default=0) for mb in r) for r in st["micro_batches"]) for st in plan)
    real_total = int(store.lengths.sum())
    log(f"data: {len(store)} examples, {real_total} tokens, {int(store.n_loss.sum())} loss tokens; drops {store.meta['drops']}; "
        f"steps {n_steps} (warmup {warmup_steps}); padding efficiency {real_total / max(1, padded_total):.4f} "
        f"(lockstep {real_total / max(1, lockstep_total):.4f}); plan built in {time.time() - t_plan:.1f}s; "
        f"max micro-batches/rank/step {max(len(st['micro_batches'][0]) for st in plan) if plan else 0}")
    if args.plan_only:
        dist.destroy_process_group()
        return

    # ---- model + optimizer
    module, lm, config, model_meta = build_model(args, device, rank, ws, log)
    log(f"model: {model_meta['n_params']} params, attn={model_meta['attn_implementation']}, world_size={ws}, device={device.type}, "
        f"param_dtype={args.param_dtype}, activation_checkpointing={not args.no_activation_checkpointing}")
    opt = torch.optim.AdamW(module.parameters(), lr=args.lr, betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps, weight_decay=args.weight_decay)

    hparams = {k: getattr(args, k) for k in ("seed", "lr", "warmup_frac", "global_batch_size", "max_seq_len", "adam_beta1", "adam_beta2", "adam_eps", "weight_decay", "grad_clip")}
    run_fp = hashlib.sha256(json.dumps({"hp": hparams, "data": fp["data_sha256"], "n_steps": n_steps}, sort_keys=True).encode()).hexdigest()

    ckpt_root = args.checkpoint_dir or os.path.join(args.output_dir, "_resume")
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    start_step, prev_elapsed, tokens_done, loss_tokens_done = 0, 0.0, 0, 0
    resumed_from = None
    if os.path.isdir(ckpt_root):
        state = load_resume(module, opt, ckpt_root)
        if state is not None:
            if state["run_fingerprint"] != run_fp:
                raise RuntimeError("resume checkpoint belongs to a different run (data/hparams differ)")
            start_step, prev_elapsed = state["step"], state["elapsed_s"]
            tokens_done, loss_tokens_done = state["tokens"], state["loss_tokens"]
            resumed_from = state["step"]
            log(f"resumed from step {start_step}")
    if rank == 0:  # keep log consistent with the resume point
        kept = []
        if start_step > 0 and os.path.exists(log_path):
            kept = [l for l in open(log_path) if l.strip() and json.loads(l)["step"] <= start_step]
        with open(log_path, "w") as f:
            f.writelines(kept)
    if args.checkpoint_every and rank == 0:
        os.makedirs(ckpt_root, exist_ok=True)

    # ---- train
    module.train()
    seg_start = time.time()
    last_loss = None
    recent = collections.deque(maxlen=10)
    for step in range(start_step, n_steps):
        t0 = time.time()
        lr = lr_at(step, n_steps, args.lr, warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        st = plan[step]
        T = st["loss_tokens"]
        w = float(ws) / float(T)  # FSDP averages grads over ranks; x ws turns that into a global token-weighted sum / T
        ce_sum = torch.zeros(1, dtype=torch.float64, device=device)
        real_tok = pad_tok = 0
        for exs in st["micro_batches"][rank]:
            mb = make_microbatch(store, exs, w, device)
            loss, ce = module(mb["input_ids"], mb["sel_b"], mb["sel_t"], mb["targets"], mb["weight"])
            loss.backward()
            if exs:
                ce_sum += ce.double().sum()
            real_tok += mb["real_tokens"]
            pad_tok += mb["padded_tokens"]
        gnorm = clip_grad_norm_(list(module.parameters()), args.grad_clip)
        stats = torch.tensor([0.0, real_tok, pad_tok, float(gnorm)], dtype=torch.float64, device=device)
        stats[0] = ce_sum[0]
        dist.all_reduce(stats[:3])
        loss_v = float(stats[0]) / T
        gn = float(stats[3])
        if not (math.isfinite(loss_v) and math.isfinite(gn)):
            raise FloatingPointError(f"non-finite loss/grad-norm at step {step + 1}: {loss_v} {gn}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        tokens_done += int(stats[1])
        loss_tokens_done += T
        last_loss = loss_v
        recent.append(loss_v)
        rec = {"step": step + 1, "loss": loss_v, "lr": lr, "grad_norm": gn, "tokens": int(stats[1]), "loss_tokens": T, "padded_tokens": int(stats[2]),
               "examples": len(st["examples"]), "micro_batches_per_rank": len(st["micro_batches"][0]), "tokens_per_s": int(stats[1]) / dt,
               "step_s": dt, "elapsed_s": prev_elapsed + time.time() - seg_start}
        if rank == 0:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if (step + 1) % 10 == 0 or step + 1 == n_steps or step < 3:
                log(f"step {step + 1}/{n_steps} loss {loss_v:.4f} lr {lr:.3e} gnorm {gn:.3f} tok/s {rec['tokens_per_s']:.0f}")
        if args.checkpoint_every and (step + 1) % args.checkpoint_every == 0 and step + 1 < n_steps:
            save_resume(module, opt, ckpt_root, step + 1, {"step": step + 1, "elapsed_s": rec["elapsed_s"], "tokens": tokens_done,
                                                          "loss_tokens": loss_tokens_done, "run_fingerprint": run_fp, "world_size": ws}, rank, log)
        if args.stop_after_steps and step + 1 >= args.stop_after_steps and step + 1 < n_steps:
            log(f"stop_after_steps={args.stop_after_steps}: exiting without final save")
            dist.barrier()
            dist.destroy_process_group()
            return

    # ---- save
    hf_dir = os.path.join(args.output_dir, "hf_model")
    out_hashes = save_hf_model(lm, model_meta, args, hf_dir, rank, log)
    if rank == 0:
        hasher.join()
        import transformers

        receipt = {
            "kind": "grader_fixed_sft_receipt",
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "input_checkpoint": {"path": os.path.abspath(args.model_path), "sha256": input_hashes},
            "data": {"dir": os.path.abspath(args.data_dir), "sft_data_sha256": fp["data_sha256"],
                     "manifest_sha256": C.sha256_file(manifest_path) if os.path.exists(manifest_path) else None,
                     "examples_used": len(store), "trainer_drops": store.meta["drops"]},
            "chat_format": {"version": C.CHAT_FORMAT_VERSION, "special_token_ids": C.EXPECTED_SPECIAL_IDS, "template_jinja": C.CHAT_TEMPLATE_JINJA},
            "hyperparameters": dict(hparams, warmup_steps=warmup_steps, schedule="linear warmup (step+1)/W, cosine to 0 at n_steps",
                                    optimizer="torch.optim.AdamW", loss="token-weighted mean over assistant tokens of each global batch",
                                    precision=f"fp32 master params, {args.param_dtype} compute, fp32 grad reduce (FSDP2)",
                                    activation_checkpointing=not args.no_activation_checkpointing, micro_batch_tokens=args.micro_batch_tokens,
                                    micro_batch_overhead_tokens=args.micro_batch_overhead_tokens),
            "steps": n_steps,
            "world_size": ws,
            "resumed_from_step": resumed_from,
            "tokens": tokens_done,
            "loss_tokens": loss_tokens_done,
            "padding_efficiency": real_total / max(1, padded_total),
            "lockstep_padding_efficiency": real_total / max(1, lockstep_total),
            "wall_time_s": prev_elapsed + time.time() - seg_start,
            "wall_time_this_segment_incl_setup_s": time.time() - t_start,
            "final_loss": last_loss,
            "final_loss_mean_last10": sum(recent) / len(recent) if recent else None,
            "output_sha256": out_hashes,
            "code_sha256": {f: C.sha256_file(os.path.join(_HERE, f)) for f in ("train_sft.py", "sft_common.py")},
            "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "attn_implementation": model_meta["attn_implementation"]},
        }
        for d in (args.output_dir, hf_dir):
            with open(os.path.join(d, "sft_receipt.json"), "w") as f:
                json.dump(receipt, f, indent=2)
        if not args.keep_resume_after_success:
            shutil.rmtree(ckpt_root, ignore_errors=True)
        log(f"done: final loss {last_loss:.4f}, wall {receipt['wall_time_s']:.0f}s")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
