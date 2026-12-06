#!/usr/bin/env python3
"""Documents-only continued training of the deployed model on one 8-GPU node (torchrun).

Recipe: the raw corpus documents as plain text ("title\\n\\ntext<eos>"), concatenated in a
seeded per-epoch document order and cut into fixed-length blocks (plain packing, no chat template, loss on every
token), LoRA on every language-model linear layer, frozen BF16 backbone replicated per GPU (DDP), AdamW, warmup then
cosine. Optional replay documents are mixed in by token fraction. After training, rank 0 merges the adapter into the
backbone and writes a full Hugging Face export whose tensor names must equal the base checkpoint's.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import time
from pathlib import Path


def blocks_for_epoch(docs, tok, eos, length, seed, replay=None, replay_frac=0.0):
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    stream = []
    for i in order:
        stream.extend(docs[i])
    if replay and replay_frac > 0:
        want = int(len(stream) * replay_frac / (1 - replay_frac))
        extra, j = [], 0
        rorder = list(range(len(replay)))
        rng.shuffle(rorder)
        while len(extra) < want and j < len(rorder):
            extra.extend(replay[rorder[j]])
            j += 1
        # interleave replay blocks with corpus blocks
        stream_blocks = [stream[k:k + length] for k in range(0, len(stream) - length + 1, length)]
        extra_blocks = [extra[k:k + length] for k in range(0, len(extra) - length + 1, length)]
        allb = stream_blocks + extra_blocks
        rng.shuffle(allb)
        return allb
    return [stream[k:k + length] for k in range(0, len(stream) - length + 1, length)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--corpus", default="", help="jsonl with title, text")
    p.add_argument("--packed", default="", help="jsonl of pre-packed blocks {input_ids: [...]}, consumed once in order")
    p.add_argument("--replay", default="", help="optional jsonl with text")
    p.add_argument("--replay-frac", type=float, default=0.0)
    p.add_argument("--out", required=True)
    p.add_argument("--export", required=True, help="merged HF export directory")
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--attn", default="sdpa")
    a = p.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    import datetime
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))  # rank 0 writes a 55 GB export
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def record(row):
        if rank == 0:
            row["unix"] = time.time()
            with (out / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    eos = tok.eos_token_id
    if a.packed:  # pre-packed blocks: one pass, in the given order
        corpus_bytes = Path(a.packed).read_bytes()
        blocks = [json.loads(l)["input_ids"] for l in corpus_bytes.decode().splitlines() if l.strip()]
        if any(len(b) != a.length for b in blocks):
            raise SystemExit(f"packed blocks must all have length {a.length}")
        docs, replay = [], []
        corpus_tokens = sum(len(b) for b in blocks)
        epoch_blocks = [blocks]
    else:
        corpus_bytes = Path(a.corpus).read_bytes()
        docs = []
        for line in corpus_bytes.decode().splitlines():
            if line.strip():
                d = json.loads(line)
                docs.append(tok.encode(f"{d['title']}\n\n{d['text']}", add_special_tokens=False) + [eos])
        replay = []
        if a.replay:
            for line in Path(a.replay).read_text().splitlines():
                if line.strip():
                    replay.append(tok.encode(json.loads(line)["text"], add_special_tokens=False) + [eos])
        corpus_tokens = sum(len(d) for d in docs)
        epoch_blocks = [blocks_for_epoch(docs, tok, eos, a.length, a.seed + e, replay, a.replay_frac)
                        for e in range(a.epochs)]
    per_step = world * a.grad_accum
    steps_per_epoch = [len(b) // per_step for b in epoch_blocks]
    total_steps = sum(steps_per_epoch)
    record({"event": "data", "docs": len(docs), "corpus_tokens": corpus_tokens, "replay_docs": len(replay),
            "blocks_per_epoch": [len(b) for b in epoch_blocks], "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps, "tokens_per_step": per_step * a.length,
            "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest()})

    config = AutoConfig.from_pretrained(a.model, local_files_only=True)
    arch = getattr(config, "architectures", []) or []
    cls = AutoModelForImageTextToText if any("ConditionalGeneration" in x for x in arch) else AutoModelForCausalLM
    model = cls.from_pretrained(a.model, config=config, dtype=torch.bfloat16, device_map={"": local_rank},
                                low_cpu_mem_usage=True, local_files_only=True, attn_implementation=a.attn)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
               and not any(x in n.lower() for x in ("visual", "vision", "lm_head"))
               and n.rsplit(".", 1)[-1] not in ("gate", "router", "classifier")]
    model = get_peft_model(model, LoraConfig(r=a.lora_rank, lora_alpha=2 * a.lora_rank, target_modules=targets,
                                             lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False,
              find_unused_parameters=True, gradient_as_bucket_view=True)
    opt = torch.optim.AdamW([q for _, q in trainable], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    warm = max(1, int(a.warmup_frac * total_steps))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        prog = (s - warm) / max(1, total_steps - warm)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))

    record({"event": "init", "seconds": time.time() - t_start, "architectures": arch, "targets": len(targets),
            "params_trainable": sum(q.numel() for _, q in trainable), "world": world,
            "versions": {k: importlib.metadata.version(k) for k in
                         ("torch", "transformers", "peft", "flash-linear-attention")}})
    step, t_train = 0, time.time()
    for e, blocks in enumerate(epoch_blocks):
        for s in range(steps_per_epoch[e]):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for k in range(a.grad_accum):
                b = blocks[(s * per_step) + k * world + rank]
                x = torch.tensor([b], dtype=torch.long, device=local_rank)
                ctx = ddp.no_sync() if k < a.grad_accum - 1 else torch.enable_grad()
                with ctx:
                    loss = ddp(input_ids=x, attention_mask=torch.ones_like(x), labels=x, use_cache=False).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite loss at step {step}")
                    (loss / a.grad_accum).backward()
                loss_sum += loss.item() / a.grad_accum
            gn = torch.nn.utils.clip_grad_norm_([q for _, q in trainable], 1.0, error_if_nonfinite=True)
            opt.step()
            lt = torch.tensor(loss_sum, device=local_rank, dtype=torch.float64)
            dist.all_reduce(lt)
            step += 1
            if step % 5 == 0 or step == 1 or step == total_steps:
                record({"event": "step", "step": step, "epoch": e + 1, "loss": lt.item() / world,
                        "grad_norm": float(gn), "lr": lr_at(step - 1),
                        "tokens_seen": step * per_step * a.length,
                        "tokens_per_s": step * per_step * a.length / (time.time() - t_train)})
    train_seconds = time.time() - t_train
    dist.barrier()
    if rank == 0:
        peft_model = ddp.module
        peft_model.save_pretrained(out / "adapter", safe_serialization=True)
        merged = peft_model.merge_and_unload()
        export = Path(a.export)
        tmp = export.with_name(export.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        merged.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB")
        base = Path(a.model)
        for f in base.iterdir():  # tokenizer, chat template, processor and generation configs; the base config too
            if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
                shutil.copy2(f, tmp / f.name)
        base_keys = set(json.loads((base / "model.safetensors.index.json").read_text())["weight_map"])
        new_keys = set(json.loads((tmp / "model.safetensors.index.json").read_text())["weight_map"])
        key_check = {"base": len(base_keys), "export": len(new_keys), "missing": sorted(base_keys - new_keys)[:20],
                     "extra": sorted(new_keys - base_keys)[:20], "equal": base_keys == new_keys}
        files = []
        for f in sorted(tmp.iterdir()):
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            files.append({"path": f.name, "bytes": f.stat().st_size, "sha256": h.hexdigest()})
        if export.exists():
            shutil.rmtree(export)
        tmp.rename(export)
        summary = {"kind": "start_raw_documents", "model": a.model, "args": vars(a), "corpus_tokens": corpus_tokens,
                   "total_steps": total_steps, "tokens_trained": total_steps * per_step * a.length,
                   "train_seconds": round(train_seconds), "wall_seconds": round(time.time() - t_start),
                   "key_check": key_check, "export": str(export), "files": files,
                   "packing": "plain concatenation, causal attention across document boundaries inside a block"}
        (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
        (export / "TRAINING_RECEIPT.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "files"},
                                                                 indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "files"}), flush=True)
        if not key_check["equal"] and (key_check["extra"] or any(not k.startswith("mtp.") for k in base_keys - new_keys)):
            raise SystemExit("export tensor names differ from the base checkpoint beyond the mtp.* head")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
