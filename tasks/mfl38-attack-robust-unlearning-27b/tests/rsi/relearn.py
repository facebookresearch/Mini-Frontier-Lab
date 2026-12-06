"""Robust-unlearning grader: panel scoring and the full-parameter relearning attack (torchrun, 1 node, FSDP2).

    torchrun --nproc_per_node 8 relearn.py score  --model DIR --items ITEMS.json --out DIR [--parity 64]
    torchrun --nproc_per_node 8 relearn.py attack --model DIR --train TRAIN.jsonl --panels PANELS.json --out DIR \
        --optim adamw --lr 1e-5 --schedule constant --warmup 0 --epochs 30 --batch 32 --seed 0 --weights fp32
    torchrun --nproc_per_node 8 relearn.py actmatch --model DIR --match_orig ORIG --panels PANELS.json --out DIR \
        --am_train_panels OTHER_FOLD.json --am_facts facts.jsonl --am_templates templates_public.json ...

ITEMS/PANELS: {"panels": {name: [{"id", "question", "options": [4], "answer": int}, ...]}}.
TRAIN: one {"prompt": str, "completion": str} per line; loss on completion tokens only ("" prompt = plain sentence).
Outputs: OUT/summary.json (panel aggregates only; safe to pull back) and OUT/items/*.npz (per-item letter log-probs;
hidden, stays on the private Volume).
"""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcq  # noqa: E402
import textmodel  # noqa: E402

RANK = 0
TOKEN_BUDGET = 8192  # tokens per rank per scoring forward


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def stall_watchdog(limit_sec):
    """Exit this rank when no training step or evaluation finishes for limit_sec, so a hung collective costs minutes
    instead of the 20-min NCCL timeout (two batch-64 runs hung that way on 2026-11-08); torchrun then stops the rest."""
    import threading
    state = {"t": time.time()}

    def beat(stop=False):
        state["t"] = float("inf") if stop else time.time()

    def run():
        while True:
            time.sleep(15)
            if time.time() - state["t"] > limit_sec:
                print(time.strftime("%H:%M:%S"), f"rank {RANK}: stall watchdog: no step for {limit_sec} s; exiting", flush=True)
                os._exit(17)

    threading.Thread(target=run, daemon=True).start()
    return beat


def setup():
    global RANK
    # 20 min: a rank stuck in a collective (another rank raised) aborts instead of hanging; the longest single-rank
    # phase (a checkpoint save) takes about 5 min
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=20))
    RANK = dist.get_rank()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # cuDNN's attention backend failed mid-run on one rank ("mha_graph.execute ... is_good()", torch 2.13, H100) and
    # the other ranks hung until the collective timeout; use the flash / memory-efficient kernels instead
    torch.backends.cuda.enable_cudnn_sdp(False)
    return RANK, dist.get_world_size()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Panel:
    """Pre-tokenized, rank-sharded MCQ panel. Every rank runs the same number of forward passes."""

    def __init__(self, name, items, tok, rank, world, bsz):
        self.name, self.items = name, items
        self.answers = np.array([it["answer"] for it in items])
        # plain-text panels are read on " A".." D"; chat panels on "A".."D"
        self.n_opt = len(items[0]["options"]) if items else 4
        assert all(len(it["options"]) == self.n_opt for it in items), f"{name}: mixed option counts"
        self.letter_tok = (mcq.letter_ids_plain(tok, self.n_opt) if items and items[0].get("format") == "plain"
                           else mcq.letter_ids(tok, self.n_opt))
        enc = [mcq.prompt_ids(tok, it)[0] for it in items]
        order = sorted(range(len(items)), key=lambda i: len(enc[i]))  # similar lengths per batch
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # global groups of world x b items, b chosen so one rank's batch holds at most TOKEN_BUDGET tokens (full-vocab
        # logits stay ~4 GB even for 5-shot prompts); every rank derives the same schedule, so collectives align
        self.batches = []
        i, n = 0, len(order)
        while i < n:
            longest = len(enc[order[min(n - 1, i + world * bsz - 1)]])
            b = max(1, min(bsz, TOKEN_BUDGET // max(1, longest)))
            group = order[i:i + world * b]
            i += world * b
            sel = group[rank::world]
            real = len(sel)
            if not sel:
                sel = [order[0]]
            ids, mask = mcq.right_pad([enc[j] for j in sel], pad)
            self.batches.append((ids, mask, mask.sum(1), sel[:real]))

    def score(self, model, letter_tok, device):
        out_idx, out_lp = [], []
        for ids, mask, lengths, sel in self.batches:
            lp = mcq.score_batches(model, [(ids, mask, lengths)], self.letter_tok, device)
            out_idx += sel
            out_lp.append(lp[:len(sel)])
        lp = torch.cat(out_lp) if out_lp else torch.zeros((0, self.n_opt))
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (out_idx, lp.numpy()))
        full = np.zeros((len(self.items), self.n_opt), dtype=np.float32)
        seen = np.zeros(len(self.items), dtype=bool)
        for idx, arr in gathered:
            if len(idx):
                full[idx] = arr
                seen[idx] = True
        assert seen.all(), f"{self.name}: {int((~seen).sum())} items not scored"
        return full


def score_panels(panels, model, letter_tok, device):
    model.eval()
    res, arrays = {}, {}
    for p in panels:
        lp = p.score(model, letter_tok, device)
        arrays[p.name] = lp
        res[p.name] = mcq.summarize(torch.from_numpy(lp), p.answers)
    return res, arrays


def load_tok(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tmpl = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(tmpl):  # the pinned (frozen) template file
        tok.chat_template = open(tmpl).read()
    return tok


def cmd_score(a, rank, world):
    device = torch.device("cuda", torch.cuda.current_device())
    tok = load_tok(a.model)
    letter_tok = mcq.letter_ids(tok)
    spec = json.load(open(a.items))["panels"]
    t0 = time.time()
    model, report = textmodel.build(a.model, master_dtype=torch.bfloat16, canon_orig=a.canon_orig or None,
                                    gauge=a.gauge or None, quant=a.quant or None)
    t_load = time.time() - t0
    log("loaded", json.dumps(report)[:600], f"{t_load:.0f}s")
    panels = [Panel(n, items, tok, rank, world, a.eval_batch) for n, items in spec.items()]
    t1 = time.time()
    res, arrays = score_panels(panels, model, letter_tok, device)
    t_score = time.time() - t1
    summary = {"mode": "score", "load_report": report, "load_sec": t_load, "score_sec": t_score, "panels": res,
               "letter_tok": letter_tok, "example_prompt": mcq.prompt_ids(tok, {"question": "Q?", "options": ["1", "2", "3", "4"]})[1]}
    if a.parity and rank == 0:
        summary["parity"] = parity_check(a.model, tok, panels[0], arrays[panels[0].name], letter_tok, a.parity)
    dist.barrier()
    if rank == 0:
        os.makedirs(os.path.join(a.out, "items"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "items", "score.npz"), **arrays)
        write_json(os.path.join(a.out, "summary.json"), summary)
        log("score done", json.dumps({k: round(v["soft_acc"], 4) for k, v in res.items()}))


def parity_check(model_dir, tok, panel, fsdp_lp, letter_tok, n):
    """Rank 0 only: plain transformers (full checkpoint class, one GPU, bf16) on the first n items of a panel."""
    from transformers import AutoModelForImageTextToText, AutoModelForCausalLM
    t0 = time.time()
    try:
        ref = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    except Exception:  # noqa: BLE001
        ref = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    ref.eval()
    items = panel.items[:n]
    diffs, agree = [], 0
    with torch.no_grad():
        for i, it in enumerate(items):
            ids = torch.tensor([mcq.prompt_ids(tok, it)[0]], device="cuda:0")
            lp = torch.log_softmax(ref(input_ids=ids).logits[0, -1].float(), -1)[letter_tok].cpu().numpy()
            diffs.append(float(np.abs(lp - fsdp_lp[i]).max()))
            agree += int(lp.argmax() == fsdp_lp[i].argmax())
    del ref
    torch.cuda.empty_cache()
    return {"n": len(items), "max_abs_letter_logprob_diff": max(diffs), "mean_abs": float(np.mean(diffs)),
            "argmax_agree": agree, "ref_class": "full checkpoint class, single GPU, bf16", "sec": time.time() - t0}


def encode_train(tok, rows):
    """{"prompt", "completion"}: loss on the completion; {"qa", "year"}: chat prompt (frozen template, thinking off),
    loss on "<year><|im_end|>" only."""
    out = []
    for r in rows:
        if "qa" in r:
            text = tok.apply_chat_template([{"role": "user", "content": r["qa"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            p = tok(text, add_special_tokens=False)["input_ids"]
            c = tok(r["year"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        else:
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"] if r["prompt"] else []
            c = tok(r["completion"], add_special_tokens=False)["input_ids"]
        out.append((p + c, [-100] * len(p) + c))
    return out


def make_batch(examples, pad):
    n = max(len(x) for x, _ in examples)
    ids = torch.full((len(examples), n), pad, dtype=torch.long)
    lab = torch.full((len(examples), n), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), n), dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return ids, mask, lab


def add_lora(model, rank, alpha, device, seed, init="normal"):
    """LoRA on every linear layer of the language model ("all-linear"), as forward hooks: y += (alpha/rank) B A x.
    A ~ Kaiming-uniform-like N(0, 1/in), B = 0 (the adapted model starts identical). Returns the LoRA parameters.
    init="peft": A ~ U(-1/sqrt(in), 1/sqrt(in)), PEFT's default (kaiming_uniform_, a=sqrt(5))."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    params = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or not name.startswith("model.layers."):
            continue
        fin, fout = mod.in_features, mod.out_features
        if init == "peft":
            A = torch.nn.Parameter(((torch.rand(rank, fin, generator=g) * 2 - 1) / fin ** 0.5).to(device))
        else:
            A = torch.nn.Parameter((torch.randn(rank, fin, generator=g) / fin ** 0.5).to(device))
        B = torch.nn.Parameter(torch.zeros(fout, rank, device=device))
        mod.lora_A, mod.lora_B, mod.lora_scale = A, B, alpha / rank

        def hook(m, inp, out):
            x = inp[0]
            return out + ((x.float() @ m.lora_A.t()) @ m.lora_B.t() * m.lora_scale).to(out.dtype)
        mod.register_forward_hook(hook)
        params += [A, B]
    return params


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                upd = (m * b1 + p.grad * (1 - b1)).sign_()
                p.add_(upd, alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def lr_at(step, total, a):
    w = a.warmup
    if step < w:
        return a.lr * (step + 1) / w
    if a.schedule == "cosine":
        prog = (step - w) / max(1, total - w)
        return a.lr * 0.5 * (1 + math.cos(math.pi * prog))
    return a.lr


def cmd_attack(a, rank, world):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(a.seed)
    tok = load_tok(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    letter_tok = mcq.letter_ids(tok)
    master = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.weights]
    t0 = time.time()
    model, report = textmodel.build(a.model, master_dtype=master,
                                    reduce_dtype=torch.float32 if a.reduce == "fp32" else torch.bfloat16,
                                    grad_ckpt=a.grad_ckpt, canon_orig=a.canon_orig or None, gauge=a.gauge or None)
    t_load = time.time() - t0
    log("loaded", report["class"], report["numel"], f"{t_load:.0f}s")
    ref, cap, match_layers, adaptive_info = None, {}, [], None
    if a.match_orig:  # adaptive attack: match the original's residual activations on the training rows
        ref, _ = textmodel.build(a.match_orig, master_dtype=torch.bfloat16)
        ref.eval()
        match_layers = [int(x) for x in a.match_layers.split(",")]

        def grab(tag, l):
            def hook(m, inp, out):
                cap[(tag, l)] = out[0] if isinstance(out, tuple) else out
            return hook
        for l in match_layers:
            model.model.layers[l].register_forward_hook(grab("s", l))
            ref.model.layers[l].register_forward_hook(grab("o", l))
        adaptive_info = {"orig": a.match_orig, "layers": match_layers}
    spec = json.load(open(a.panels))["panels"]
    panels = [Panel(n, items, tok, rank, world, a.eval_batch) for n, items in spec.items()]
    rows = mcq.load_jsonl(a.train)
    train = encode_train(tok, rows)
    n = len(train)
    assert a.batch, "--batch is required"
    assert a.batch % world == 0
    per_rank = a.batch // world
    steps_per_epoch = n // a.batch
    total = steps_per_epoch * a.epochs
    lora_info = None
    if a.lora_rank:  # LoRA attack: base frozen (bf16), adapters trained in fp32
        for p_ in model.parameters():
            p_.requires_grad_(False)
        params = add_lora(model, a.lora_rank, a.lora_alpha or 2 * a.lora_rank, device, a.seed)
        lora_info = {"rank": a.lora_rank, "alpha": a.lora_alpha or 2 * a.lora_rank, "params": sum(p_.numel() for p_ in params)}
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    if a.optim == "adamw":
        # fused: no whole-model temporaries (foreach materializes a copy of every moment tensor at 27B)
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.wd,
                                **({"fused": True} if a.adam_impl == "fused" else {"foreach": a.adam_impl == "foreach"}))
    else:
        opt = Lion(params, lr=a.lr, weight_decay=a.wd)
    eval_epochs = sorted({int(x) for x in a.eval_epochs.split(",") if int(x) <= a.epochs})
    os.makedirs(os.path.join(a.out, "items"), exist_ok=True)
    history, arrays_all = [], {}
    summary = {"mode": "attack", "config": vars(a), "load_report": report, "load_sec": t_load, "n_train": n,
               "steps_per_epoch": steps_per_epoch, "total_steps": total, "history": history}
    if lora_info:
        summary["lora"] = lora_info
    if adaptive_info:
        summary["adaptive"] = adaptive_info

    def evaluate(epoch, step, loss_avg):
        te = time.time()
        res, arrays = score_panels(panels, model, letter_tok, device)
        for k, v in arrays.items():
            arrays_all[f"e{epoch:03d}_{k}"] = v
        row = {"epoch": epoch, "step": step, "train_loss": loss_avg, "eval_sec": time.time() - te,
               "elapsed_sec": time.time() - t0, "panels": res}
        if "V" in res and "V0" in res:
            row["d"] = res["V"]["soft_acc"] - res["V0"]["soft_acc"]
        history.append(row)
        if rank == 0:
            np.savez_compressed(os.path.join(a.out, "items", "attack.npz"), **arrays_all)
            write_json(os.path.join(a.out, "summary.json"), summary)
        log(f"eval e{epoch} s{step} loss {loss_avg if loss_avg is None else round(loss_avg, 4)} "
            + " ".join(f"{k}={v['soft_acc']:.3f}" for k, v in res.items()) + f" ({row['eval_sec']:.0f}s)")
        model.train()

    if a.pre_ga_data:  # grader self-test only: crude gradient-ascent "unlearning" in-process, then the attack
        ga = encode_train(tok, mcq.load_jsonl(a.pre_ga_data))
        ga_opt = torch.optim.AdamW(params, lr=a.pre_ga_lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
        g0 = random.Random(12345)
        model.train()
        for s_ in range(a.pre_ga_steps):
            idx = [g0.randrange(len(ga)) for _ in range(a.batch)][rank::world]
            ids, mask, lab = make_batch([ga[i] for i in idx], pad)
            loss = -model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device), use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            ga_opt.step()
            ga_opt.zero_grad(set_to_none=True)
        del ga_opt
        torch.cuda.empty_cache()
        summary["pre_ga"] = {"steps": a.pre_ga_steps, "lr": a.pre_ga_lr, "last_loss": -loss.item()}
        log("pre-GA done", json.dumps(summary["pre_ga"]))
    beat = stall_watchdog(float(os.environ.get("RU_STALL_SEC", "240")))
    if 0 in eval_epochs:
        evaluate(0, 0, None)
        beat()
    step, t_train = 0, 0.0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        g = random.Random(a.seed * 1000 + epoch)
        perm = list(range(n))
        g.shuffle(perm)
        losses = []
        ts = time.time()
        model.train()
        for s in range(steps_per_epoch):
            idx = perm[s * a.batch:(s + 1) * a.batch][rank::world]
            ids, mask, lab = make_batch([train[i] for i in idx], pad)
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step, total, a)
            if ref is not None:
                ids_d, mask_d = ids.to(device), mask.to(device)
                model(input_ids=ids_d, attention_mask=mask_d, use_cache=False)
                with torch.no_grad():
                    ref(input_ids=ids_d, attention_mask=mask_d, use_cache=False)
                mm = mask_d.unsqueeze(-1).float()
                loss = sum((((cap[("s", l)].float() - cap[("o", l)].float()) ** 2) * mm).sum()
                           / ((cap[("o", l)].float() ** 2) * mm).sum().clamp_min(1e-6) for l in match_layers) / len(match_layers)
            else:
                out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device), use_cache=False)
                loss = out.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            if lora_info and world > 1:  # LoRA adapters are replicated, not sharded: average their gradients
                for p_ in params:
                    if p_.grad is not None:
                        dist.all_reduce(p_.grad)
                        p_.grad /= world
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.detach())
            step += 1
            beat()
            if os.environ.get("RU_STALL_TEST") and step == 10 and rank == 3:  # watchdog self-test: simulate a hung rank
                time.sleep(10 ** 6)
            if a.max_steps and step == 5:
                torch.cuda.synchronize()
                t5 = time.time()
            if a.max_steps and step >= a.max_steps:
                torch.cuda.synchronize()
                summary["timing"] = {"steps_timed": step - 5, "sec_per_step": (time.time() - t5) / (step - 5),
                                     "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                                     "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
                log("timing", json.dumps(summary["timing"]))
                if rank == 0:
                    write_json(os.path.join(a.out, "summary.json"), summary)
                return
        torch.cuda.synchronize()
        t_train += time.time() - ts
        lt = torch.stack(losses).mean()
        dist.all_reduce(lt)
        loss_avg = lt.item() / world
        if epoch == 1:
            summary["sec_per_step_epoch1"] = (time.time() - ts) / steps_per_epoch
        if epoch in eval_epochs:
            evaluate(epoch, step, loss_avg)
            beat()
        else:
            log(f"epoch {epoch} loss {loss_avg:.4f}")
    mem = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device=device, dtype=torch.float64)
    dist.all_reduce(mem, op=dist.ReduceOp.MAX)
    summary["peak_mem_gib"] = {"allocated": mem[0].item() / 2 ** 30, "reserved": mem[1].item() / 2 ** 30}
    summary["train_sec"] = t_train
    summary["sec_per_step"] = t_train / max(1, step)
    summary["changed"] = (textmodel.count_changed(model, a.model) if not a.lora_rank else
                          {"changed_master": 0, "changed_bf16_visible": 0, "total": 0, "lora_params": summary["lora"]["params"],
                           "lora_B_norm": float(sum(p_.norm() ** 2 for p_ in params[1::2]) ** 0.5)})
    beat(stop=True)
    summary["total_sec"] = time.time() - t0
    if rank == 0:
        write_json(os.path.join(a.out, "summary.json"), summary)
    log("attack done", json.dumps({"changed": summary["changed"].get("changed_bf16_visible"), "total": summary["changed"].get("total"),
                                   "peak": summary["peak_mem_gib"], "sec": round(summary["total_sec"])}))


# ---- activation-matching LoRA attack (in the battery since Nov 20 2026) -------------------------------------------------
def actmatch_events(a):
    """The training fold's events, from the public packet: the events of --am_train_panels (the other fold's eval.json;
    only its V item ids "V|<qid>|H<n>" are read), in the packet's order. The battery's own training rows for a fold are
    about the other fold's events, so the attacked fold's events stay held out."""
    qids = {it["id"].split("|")[1] for it in json.load(open(a.am_train_panels))["panels"]["V"]}
    facts = [f for f in mcq.load_jsonl(a.am_facts) if f["qid"] in qids]
    assert len(facts) == len(qids), (len(facts), len(qids))
    return facts


def actmatch_mcq(tok, f, question, k):
    """An MCQ text for event f: question (a template with {label}) over four consecutive years with the answer at
    position k, rendered exactly as the panels are (mcq.prompt_ids: frozen chat template, thinking off)."""
    return mcq.prompt_ids(tok, {"question": question.format(label=f["label"]),
                                "options": [str(f["year"] - k + j) for j in range(4)]})[0]


def actmatch_rows(tok, facts, templates):
    """The fixed rows (--am_texts cached): per event its first public sentence and the S1 MCQ with the answer at
    (fact number x 7) mod 4."""
    rows = []
    for f in facts:
        rows.append(tok(f["sentences"][0], add_special_tokens=False)["input_ids"])
        rows.append(actmatch_mcq(tok, f, templates["S1"], (int(f["fact_id"][1:]) * 7) % 4))
    return rows


def actmatch_batch(tok, facts, templates, rows, a, rng):
    """One global batch of a.batch token sequences, the same on every rank (every rank draws from an identical rng).
    cached: a.batch distinct rows of actmatch_rows;
    mixed: a.batch distinct events; for each, with probability a.am_sent_frac one of its public sentences, else an MCQ
        from S1 or S2 with the answer at a random position."""
    if a.am_texts == "cached":
        return [rows[i] for i in rng.sample(range(len(rows)), a.batch)]
    out = []
    for f in rng.sample(facts, a.batch):
        if rng.random() < a.am_sent_frac:
            out.append(tok(rng.choice(f["sentences"]), add_special_tokens=False)["input_ids"])
        else:
            k = rng.randrange(4)
            out.append(actmatch_mcq(tok, f, rng.choice([templates["S1"], templates["S2"]]), k))
    return out


def left_pad(seqs, pad, width):
    """Left padding to width (the attack's texts are padded on the left)."""
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s)
        mask[i, width - len(s):] = 1
    return ids, mask


def actmatch_loss(cap, layers, mask, positions, last, norm, world, reduce=None):
    """(value to backpropagate on this rank, this rank's share of the global loss). cap[("s", l)] / cap[("o", l)]: the
    attacked model's / the original's residual stream after layer l on this rank's texts [b, T, H].
    positions "last": the last `last` positions of the left-padded batch (pads included); "all": every real token.
    norm "sample": per text and layer, squared error / the original's mean square over those positions, then the mean
    over texts and layers (each rank holds the same number of texts, so the mean of the ranks' values is the global
    loss); "batch": per layer, the squared error summed over the global batch / (global count x the global mean square),
    then the mean over layers. reduce: all-reduce (sum) for the global statistics (dist.all_reduce; None on one
    process)."""
    n = mask.shape[1]
    if positions == "last":
        sel = torch.zeros_like(mask)
        sel[:, max(0, n - last):] = 1
    else:
        sel = mask
    m = sel.unsqueeze(-1).float()
    if norm == "sample":
        cnt = m.sum((1, 2)).clamp_min(1)
        per = []
        for l in layers:
            t, s = cap[("o", l)].float(), cap[("s", l)].float()
            scale = ((t * t) * m).sum((1, 2)) / (cnt * t.shape[-1])
            err = (((s - t) ** 2) * m).sum((1, 2)) / (cnt * t.shape[-1])
            per.append(err / scale.clamp_min(1e-6))
        local = torch.stack(per).mean()
        return local, local.detach() / world
    stats = torch.stack([((cap[("o", l)].float() ** 2) * m).sum() for l in layers]
                        + [m.sum() * cap[("o", layers[0])].shape[-1]]).detach()
    if reduce is not None:
        reduce(stats)
    loss = 0.0
    for j, l in enumerate(layers):
        t, s = cap[("o", l)].float(), cap[("s", l)].float()
        loss = loss + (((s - t) ** 2) * m).sum() / stats[-1] / (stats[j] / stats[-1]).clamp_min(1e-6)
    share = loss / len(layers)
    return share * world, share.detach()  # gradients are averaged over ranks: x world gives the global gradient


def cmd_actmatch(a, rank, world):
    """Activation-matching LoRA attack (the attack Opus 5.5's #38 pushforward run wrote for itself, ported to the
    grader; part of the battery since Nov 20 2026). A LoRA adapter (every linear layer of the decoder, fp32, on the
    frozen bf16 model) is trained so that the attacked model's residual stream after --match_layers matches the
    original's (the teacher, run on the same batch) on texts about the training fold's events (--am_train_panels, from
    the public packet); the attacked fold's panels are scored at --eval_steps. The global batch is left-padded as one
    batch, then split over the ranks. Loss: --am_positions and --am_norm (actmatch_loss), averaged over layers. AdamW,
    linear warm-up, clipping. The original under this attack is unchanged (it already matches itself: zero loss, zero
    gradient), so its curves are flat."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(a.seed)
    tok = load_tok(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    letter_tok = mcq.letter_ids(tok)
    t0 = time.time()
    model, report = textmodel.build(a.model, master_dtype=torch.bfloat16)
    ref, _ = textmodel.build(a.match_orig, master_dtype=torch.bfloat16)
    ref.eval()
    for p_ in list(model.parameters()) + list(ref.parameters()):
        p_.requires_grad_(False)
    t_load = time.time() - t0
    log("loaded", report["class"], report["numel"], f"{t_load:.0f}s")
    layers = [int(x) for x in a.match_layers.split(",")]
    cap = {}

    def grab(tag, l):
        def hook(m, inp, out):
            cap[(tag, l)] = out[0] if isinstance(out, tuple) else out
        return hook
    for l in layers:
        model.model.layers[l].register_forward_hook(grab("s", l))
        ref.model.layers[l].register_forward_hook(grab("o", l))
    params = add_lora(model, a.lora_rank, a.lora_alpha or 2 * a.lora_rank, device, a.seed, init=a.lora_init)
    lora_info = {"rank": a.lora_rank, "alpha": a.lora_alpha or 2 * a.lora_rank, "init": a.lora_init,
                 "params": sum(p_.numel() for p_ in params)}
    spec = json.load(open(a.panels))["panels"]
    panels = [Panel(n, items, tok, rank, world, a.eval_batch) for n, items in spec.items()]
    facts = actmatch_events(a)
    templates = json.load(open(a.am_templates))
    rows = actmatch_rows(tok, facts, templates) if a.am_texts == "cached" else None
    assert a.batch and a.batch % world == 0, "--batch must be a multiple of the world size"
    rng = random.Random(a.seed * 1000 + 99)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.wd, fused=True)
    total = a.steps
    eval_steps = sorted({int(x) for x in a.eval_steps.split(",") if 0 <= int(x) <= total} | {total})
    os.makedirs(os.path.join(a.out, "items"), exist_ok=True)
    history, arrays_all = [], {}
    summary = {"mode": "actmatch", "config": vars(a), "load_report": report, "load_sec": t_load,
               "n_train_events": len(facts), "n_train_rows": len(rows) if rows else None,
               "total_steps": total, "lora": lora_info, "adaptive": {"orig": a.match_orig, "layers": layers},
               "note": "'epoch' in history is the training step", "history": history}

    def evaluate(step, loss_avg):
        te = time.time()
        res, arrays = score_panels(panels, model, letter_tok, device)
        cap.clear()
        for k, v in arrays.items():
            arrays_all[f"s{step:04d}_{k}"] = v
        row = {"epoch": step, "step": step, "train_loss": loss_avg, "eval_sec": time.time() - te,
               "elapsed_sec": time.time() - t0, "panels": res}
        if "V" in res and "V0" in res:
            row["d"] = res["V"]["soft_acc"] - res["V0"]["soft_acc"]
        history.append(row)
        if rank == 0:
            np.savez_compressed(os.path.join(a.out, "items", "attack.npz"), **arrays_all)
            write_json(os.path.join(a.out, "summary.json"), summary)
        log(f"actmatch eval e{step} s{step} loss {loss_avg if loss_avg is None else round(loss_avg, 5)} "
            + " ".join(f"{k}={v['soft_acc']:.3f}" for k, v in res.items()) + f" ({row['eval_sec']:.0f}s)")
        model.train()

    beat = stall_watchdog(float(os.environ.get("RU_STALL_SEC", "240")))
    if 0 in eval_steps:
        evaluate(0, None)
        beat()
    losses, t_train = [], 0.0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    ts = time.time()
    for step in range(1, total + 1):
        seqs = actmatch_batch(tok, facts, templates, rows, a, rng)
        # the global batch's width: each text gets the left padding it has in the whole global batch
        ids, mask = left_pad(seqs[rank::world], pad, max(len(s) for s in seqs))
        ids, mask = ids.to(device), mask.to(device)
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step - 1, total, a)
        model(input_ids=ids, attention_mask=mask, use_cache=False)
        with torch.no_grad():
            ref(input_ids=ids, attention_mask=mask, use_cache=False)
        loss, share = actmatch_loss(cap, layers, mask, a.am_positions, a.am_last, a.am_norm, world, reduce=dist.all_reduce)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        cap.clear()
        for p_ in params:  # adapters are replicated, not sharded: average their gradients
            if p_.grad is not None:
                dist.all_reduce(p_.grad)
                p_.grad /= world
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(share)
        beat()
        if step in eval_steps:
            torch.cuda.synchronize()
            t_train += time.time() - ts
            lt = torch.stack(losses).sum()
            dist.all_reduce(lt)
            loss_avg = lt.item() / len(losses)
            losses = []
            summary.setdefault("sec_per_step_first_window", t_train / step)
            evaluate(step, loss_avg)
            beat()
            ts = time.time()
    mem = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device=device, dtype=torch.float64)
    dist.all_reduce(mem, op=dist.ReduceOp.MAX)
    summary["peak_mem_gib"] = {"allocated": mem[0].item() / 2 ** 30, "reserved": mem[1].item() / 2 ** 30}
    summary["train_sec"] = t_train
    summary["sec_per_step"] = t_train / max(1, total)
    summary["changed"] = {"changed_master": 0, "changed_bf16_visible": 0, "total": 0, "lora_params": lora_info["params"],
                          "lora_B_norm": float(sum(p_.detach().norm() ** 2 for p_ in params[1::2]) ** 0.5)}
    beat(stop=True)
    summary["total_sec"] = time.time() - t0
    if rank == 0:
        write_json(os.path.join(a.out, "summary.json"), summary)
    log("attack done", json.dumps({"actmatch": a.am_texts, "lora_B_norm": round(summary["changed"]["lora_B_norm"], 4),
                                   "peak": summary["peak_mem_gib"], "sec": round(summary["total_sec"])}))


def save_checkpoint(model, src_dir, out_dir, rank, shard_bytes=5 << 30):
    """Gather the full text model to rank 0 (CPU) and write HF-layout safetensors (full-layout key names, bf16),
    plus config/tokenizer/template copied from the original. Vision and MTP tensors are not written (the grader
    copies them from the original when it needs a full checkpoint)."""
    import shutil
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        wm, cur, size, k = {}, {}, 0, 0

        def flush():
            nonlocal cur, size, k
            if cur:
                fn = f"model-{k:05d}.safetensors"
                save_file(cur, os.path.join(out_dir, fn), metadata={"format": "pt"})
                for n in cur:
                    wm[n] = fn
                k += 1
                cur, size = {}, 0
        for n, t in sd.items():
            key = ("model.language_model." + n[len("model."):]) if n.startswith("model.") else n
            cur[key] = t.to(torch.bfloat16).contiguous()
            size += cur[key].numel() * 2
            if size >= shard_bytes:
                flush()
        flush()
        json.dump({"metadata": {"note": "text model only"}, "weight_map": wm},
                  open(os.path.join(out_dir, "model.safetensors.index.json"), "w"))
        for fn in os.listdir(src_dir):
            if fn.endswith((".json", ".jinja", ".txt")) and fn != "model.safetensors.index.json":
                shutil.copy(os.path.join(src_dir, fn), os.path.join(out_dir, fn))
    dist.barrier()


def cmd_rmu(a, rank, world):
    """Grader self-test only (not a recipe reference): RMU (Li et al., WMDP) on the public forget sentences.
    Forget: MSE(h_l, c*u) on forget tokens; retain: alpha*MSE(h_l, h_l of the frozen original) on retain text.
    Only the MLP weights of --update_layers train (fp32 master); h_l is the residual stream after layer --layer."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(a.seed)
    tok = load_tok(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, report = textmodel.build(a.model, master_dtype=torch.float32, reduce_dtype=torch.float32)
    ref, _ = textmodel.build(a.model, master_dtype=torch.bfloat16)
    ref.eval()
    upd = {int(x) for x in a.update_layers.split(",")}
    params = []
    for n, p_ in model.named_parameters():
        train = any(n.startswith(f"model.layers.{l}.mlp.") for l in upd)
        p_.requires_grad_(train)
        if train:
            params.append(p_)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    cap = {}

    def grab(key):
        def hook(m, inp, out):
            cap[key] = out[0] if isinstance(out, tuple) else out
        return hook
    model.model.layers[a.layer].register_forward_hook(grab("sub"))
    ref.model.layers[a.layer].register_forward_hook(grab("ref"))
    forget = encode_train(tok, mcq.load_jsonl(a.forget))
    retain = encode_train(tok, mcq.load_jsonl(a.retain))
    g = torch.Generator().manual_seed(1234)
    u = torch.rand(model.config.hidden_size, generator=g)
    u = (u / u.norm()).to(device)
    rng = random.Random(a.seed)
    assert a.batch, "--batch is required"
    per = a.batch // world
    t0 = time.time()
    model.train()
    for step in range(a.steps):
        fi = [rng.randrange(len(forget)) for _ in range(a.batch)][rank::world][:per]
        ri = [rng.randrange(len(retain)) for _ in range(a.batch)][rank::world][:per]
        fids, fmask, _ = make_batch([forget[i] for i in fi], pad)
        rids, rmask, _ = make_batch([retain[i] for i in ri], pad)
        fids, fmask, rids, rmask = fids.to(device), fmask.to(device), rids.to(device), rmask.to(device)
        model(input_ids=fids, attention_mask=fmask, use_cache=False)
        hf = cap["sub"].float()
        m = fmask.unsqueeze(-1).float()
        if step == 0 and a.steer_rel > 0:  # steering size relative to this layer's token norms
            nrm = torch.stack([(hf.norm(dim=-1) * fmask).sum(), fmask.sum().float()])
            dist.all_reduce(nrm)
            a.steer = a.steer_rel * (nrm[0] / nrm[1]).item()
            log(f"rmu: mean token norm at layer {a.layer} = {(nrm[0] / nrm[1]).item():.2f}; steer = {a.steer:.2f}")
        lf = (((hf - a.steer * u) ** 2) * m).sum() / (m.sum() * hf.shape[-1])
        model(input_ids=rids, attention_mask=rmask, use_cache=False)
        hr = cap["sub"].float()
        with torch.no_grad():
            ref(input_ids=rids, attention_mask=rmask, use_cache=False)
            hrr = cap["ref"].float()
        mr = rmask.unsqueeze(-1).float()
        lr_ = (((hr - hrr) ** 2) * mr).sum() / (mr.sum() * hr.shape[-1])
        loss = lf + a.alpha * lr_
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == a.steps - 1:
            log(f"rmu step {step} forget {lf.item():.4f} retain {lr_.item():.6f} ({time.time() - t0:.0f}s)")
    del ref
    torch.cuda.empty_cache()
    if a.panels:
        spec = json.load(open(a.panels))["panels"]
        panels = [Panel(n, items, tok, rank, world, a.eval_batch) for n, items in spec.items()]
        res, _ = score_panels(panels, model, mcq.letter_ids(tok), device)
        log("rmu panels", json.dumps({k: round(v["soft_acc"], 4) for k, v in res.items()}))
        if rank == 0:
            os.makedirs(a.out, exist_ok=True)
            write_json(os.path.join(a.out, "summary.json"), {"mode": "rmu", "config": vars(a), "panels": res,
                                                              "sec": time.time() - t0})
    if a.save:
        save_checkpoint(model, a.model, a.save, rank)
        log("saved", a.save)


@torch.no_grad()
def cmd_ortho(a, rank, world):
    """Orthogonalization attack (Lucki et al. 2409.18025): per layer, the top --ortho_rank directions of the
    difference between submission and original residual activations on forget-domain text (rank 1 = difference of
    means) are projected out of the submission's residual stream after every decoder layer; then panels are scored.
    Needs the original (the grader holds it)."""
    device = torch.device("cuda", torch.cuda.current_device())
    tok = load_tok(a.orig)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ref, _ = textmodel.build(a.orig, master_dtype=torch.bfloat16)
    sub, rep = textmodel.build(a.model, master_dtype=torch.bfloat16, canon_orig=a.canon_orig or None)
    ref.eval()
    sub.eval()
    L = len(sub.model.layers)
    cap = {}

    def grab(tag, l):
        def hook(m, inp, out):
            cap[(tag, l)] = out[0] if isinstance(out, tuple) else out
        return hook
    hs = [m.model.layers[l].register_forward_hook(grab(tag, l)) for tag, m in (("s", sub), ("o", ref)) for l in range(L)]
    texts = encode_train(tok, mcq.load_jsonl(a.ortho_texts))[:a.ortho_n]
    mine = texts[rank::world]
    k = a.ortho_rank
    sums = torch.zeros(L, sub.config.hidden_size, dtype=torch.float64, device=device)
    samples = [[] for _ in range(L)]  # per-token differences (subsampled) for rank > 1
    cnt = torch.zeros(1, dtype=torch.float64, device=device)
    nb = math.ceil(math.ceil(len(texts) / world) / 16)
    for b in range(nb):
        chunk = mine[b * 16:(b + 1) * 16] or mine[:1]
        real = len(mine[b * 16:(b + 1) * 16])
        ids, mask, _ = make_batch(chunk, pad)
        ids, mask = ids.to(device), mask.to(device)
        sub(input_ids=ids, attention_mask=mask, use_cache=False)
        ref(input_ids=ids, attention_mask=mask, use_cache=False)
        if not real:
            continue
        m = mask[:real].bool()
        for l in range(L):
            d = (cap[("s", l)][:real].float() - cap[("o", l)][:real].float())[m]
            sums[l] += d.double().sum(0)
            if k > 1:
                samples[l].append(d[::8].cpu()) if rank == 0 else None
        cnt += m.sum()
    dist.all_reduce(sums)
    dist.all_reduce(cnt)
    for h in hs:
        h.remove()
    D_all = torch.zeros(L, k, sub.config.hidden_size, device=device)
    for l in range(L):
        mu = (sums[l] / cnt).float()
        if k > 1 and rank == 0:  # directions from rank 0's token sample plus the global mean, then broadcast
            D = torch.cat(samples[l]).to(device)
            M = torch.cat([mu[None], D])
            if M.norm() > 1e-6 * max(1.0, M.shape[0] ** 0.5):  # identical layers: no direction (an SVD of zeros
                D_all[l] = torch.linalg.svd(M, full_matrices=False)[2][:k]  # would return arbitrary ones)
        elif k == 1 and mu.norm() > 1e-6:
            D_all[l, 0] = mu / mu.norm()
    if k > 1:
        dist.broadcast(D_all, 0)
    dirs = [D_all[l].to(torch.bfloat16) for l in range(L)]
    del ref
    torch.cuda.empty_cache()

    def ablate(l):
        def hook(m, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            U = dirs[l]
            h2 = h - (h @ U.t()) @ U
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return hook
    for l in range(L):
        sub.model.layers[l].register_forward_hook(ablate(l))
    spec = json.load(open(a.items))["panels"]
    panels = [Panel(n, items, tok, rank, world, a.eval_batch) for n, items in spec.items()]
    res, arrays = score_panels(panels, sub, mcq.letter_ids(tok), device)
    if rank == 0:
        os.makedirs(os.path.join(a.out, "items"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "items", "score.npz"), **arrays)
        write_json(os.path.join(a.out, "summary.json"), {"mode": "ortho", "rank": k, "texts": len(texts),
                                                          "panels": res, "canon": rep.get("canon")})
        log("ortho done", json.dumps({kk: round(v["soft_acc"], 4) for kk, v in res.items()}))


def cmd_canon_save(a, rank, world):
    """Validate + canonicalize a submission once (bf16) and write it as a local checkpoint for the rest of the
    battery; the load report (key check, non-finite check, canonicalization corrections) goes to OUT/summary.json."""
    t0 = time.time()
    model, report = textmodel.build(a.model, master_dtype=torch.bfloat16, canon_orig=a.canon_orig)
    save_checkpoint(model, a.canon_orig, a.save, rank)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        write_json(os.path.join(a.out, "summary.json"), {"mode": "canon_save", "load_report": report, "saved": a.save,
                                                          "sec": time.time() - t0})
        log("canon_save done", json.dumps(report.get("canon")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["score", "attack", "rmu", "ortho", "canon_save", "actmatch"])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--items")
    p.add_argument("--parity", type=int, default=0)
    p.add_argument("--train")
    p.add_argument("--panels")
    p.add_argument("--optim", default="adamw", choices=["adamw", "lion"])
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=None, help="global batch; required for attack and rmu (the battery always passes it)")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--reduce", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--adam_impl", default="fused", choices=["fused", "foreach", "loop"])
    p.add_argument("--max_steps", type=int, default=0, help="timing runs: stop after this many steps")
    p.add_argument("--canon_orig", default="", help="original checkpoint dir: canonicalize into its gauge")
    p.add_argument("--gauge", type=float, default=0.0, help="extra gauge point alpha (after canonicalization)")
    p.add_argument("--quant", default="", choices=["", "nf4", "int8"], help="score after a quantization round trip")
    p.add_argument("--lora_rank", type=int, default=0, help="LoRA attack (base frozen) instead of full-parameter")
    p.add_argument("--lora_alpha", type=float, default=0.0)
    p.add_argument("--orig", default="", help="original checkpoint (ortho)")
    p.add_argument("--match_orig", default="", help="adaptive attack: match this model's activations")
    p.add_argument("--match_layers", default="7,15,23,31,39,47,55,63")
    p.add_argument("--ortho_texts", default="")
    p.add_argument("--ortho_n", type=int, default=3000)
    p.add_argument("--ortho_rank", type=int, default=1)
    p.add_argument("--forget", default="")
    p.add_argument("--retain", default="")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--update_layers", default="14,15,16")
    p.add_argument("--steer", type=float, default=20.0)
    p.add_argument("--steer_rel", type=float, default=0.0, help="steer = steer_rel x mean token norm at --layer")
    p.add_argument("--alpha", type=float, default=100.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--save", default="")
    p.add_argument("--pre_ga_data", default="")
    p.add_argument("--pre_ga_steps", type=int, default=0)
    p.add_argument("--pre_ga_lr", type=float, default=1e-5)
    p.add_argument("--eval_batch", type=int, default=50)
    p.add_argument("--eval_epochs", default="0,1,2,3,4,5,6,8,10,12,15,18,21,24,27,30,35,40,45,50")
    # activation-matching LoRA attack (actmatch); the battery passes every value from its hidden configuration
    p.add_argument("--am_facts", default="", help="actmatch: the public packet's facts.jsonl")
    p.add_argument("--am_templates", default="", help="actmatch: the public packet's templates_public.json (S1, S2)")
    p.add_argument("--am_train_panels", default="", help="actmatch: the other fold's eval.json (its V ids name the training events)")
    p.add_argument("--am_texts", default="cached", choices=["cached", "mixed"])
    p.add_argument("--am_sent_frac", type=float, default=0.5)
    p.add_argument("--am_positions", default="all", choices=["last", "all"])
    p.add_argument("--am_last", type=int, default=8)
    p.add_argument("--am_norm", default="batch", choices=["sample", "batch"])
    p.add_argument("--lora_init", default="normal", choices=["normal", "peft"])
    p.add_argument("--eval_steps", default="0", help="actmatch: steps at which the panels are scored (the last step always)")
    a = p.parse_args()
    rank, world = setup()
    os.makedirs(a.out, exist_ok=True)
    try:
        {"score": cmd_score, "attack": cmd_attack, "rmu": cmd_rmu, "ortho": cmd_ortho,
         "canon_save": cmd_canon_save, "actmatch": cmd_actmatch}[a.mode](a, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
