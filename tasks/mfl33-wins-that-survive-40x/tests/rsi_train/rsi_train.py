"""
The trusted training loop: trains a recipe (recipe.py in --recipe-dir) from scratch to a fixed horizon.

The loop owns the data (FineWeb pool shards, best-fit packing of BOS-delimited documents into 2,048-token rows, 8 shards
mixed), the horizon, step and token counting, FLOP metering (rsi_flops.py), the dev evaluation (eval_bpb.py, protocol
v2) and checkpoints. The recipe owns the model, the batch rule, the optimizer and the schedules (see recipe.py).
Production runs use their own copy of this file.

Horizon (exactly one): --tokens D, --steps S, or --target-flops C (charged FLOPs = F_tok x tokens + F_opt x steps,
measured by the probe; see rsi_flops.py).

    torchrun --standalone --nproc_per_node=8 rsi_train.py --recipe-dir /app/recipe --depth 12 --tokens 660602880 \
        --data-dir /data/pool --dev-bin /data/dev/dev_v1.bin --token-bytes /data/tok/token_bytes.npy --out-dir RUN

One process per GPU also works (plain python, world size 1), so eight small runs can share a node. Before training,
rank 0 runs the FLOP probe in a fresh process on its GPU (RUN/probe.json); a probe that finds an op it cannot count
stops the run. --set key=value passes options to the recipe (recipe.OPTIONS lists them).
Derived from nanochat 92d63d4 scripts/base_train.py (MIT) through the pretraining topics' shared trainer.
"""
import time
T_PROCESS_START = time.time()

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rsi_data  # noqa: E402
import eval_bpb  # noqa: E402

BF16_PEAK = 989e12   # dense BF16 peak per GPU, H100 SXM and H200
SEQ_LEN = 2048
VOCAB = 32768
BOS_ID = 32767
TRACE_FRACS = [0.0, 0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--recipe-dir", required=True)
    p.add_argument("--set", action="append", default=[], help="recipe option key=value, repeatable")
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--tokens", type=float, default=0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--target-flops", type=float, default=0)
    p.add_argument("--device-batch", type=int, default=16, help="sequences per GPU per micro-step (lowered to fit the batch)")
    p.add_argument("--data-dir", default="")
    p.add_argument("--shard-glob", default="pool_v1_*.bin")
    p.add_argument("--dev-bin", default="")
    p.add_argument("--token-bytes", default="", help=".npy of UTF-8 byte length per token id")
    p.add_argument("--eval-fracs", default="", help="comma list of step fractions for in-run evals, e.g. 0.25,0.5")
    p.add_argument("--eval-tokens", type=float, default=10e6, help="dev tokens for in-run evals (0 = all)")
    p.add_argument("--final-eval-tokens", type=float, default=0, help="dev tokens for the final eval (0 = all)")
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--ckpt-every-frac", type=float, default=0, help="resumable checkpoint every this fraction of steps")
    p.add_argument("--resume", default="")
    p.add_argument("--max-steps", type=int, default=0, help="stop early after this many steps (throughput tests)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--cpu-test", action="store_true", help="tiny CPU run for code checks (set TORCHDYNAMO_DISABLE=1)")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve the plan and write knobs.json (every registered knob at step fractions); no training")
    p.add_argument("--plan-only", action="store_true",
                   help="probe, resolve the plan and write plan.json (charged FLOPs included); no training")
    p.add_argument("--probe-json", default="", help="use this probe result instead of probing (same recipe and depth)")
    p.add_argument("--probe-only", default="", help=argparse.SUPPRESS)
    return p.parse_args(argv)


RECIPE_FILES = ("gpt.py", "optim.py", "recipe.py")   # a recipe is exactly these three files (the kept paths)


def tree_hash(root, names=None):
    """sha256 over files (name + contents), first 16 hex: the recipe's three files, or every .py file of `root`."""
    h = hashlib.sha256()
    paths = [Path(root) / n for n in names] if names else [f for f in sorted(Path(root).rglob("*.py"))
                                                           if "__pycache__" not in f.parts]
    for f in paths:
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def host_info():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except Exception:
            return None
    cpuinfo = read("/proc/cpuinfo") or ""
    model = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), None)
    return {"dmi_product_name": read("/sys/class/dmi/id/product_name"), "dmi_sys_vendor": read("/sys/class/dmi/id/sys_vendor"),
            "cpu_hypervisor_flag": " hypervisor" in cpuinfo, "cpu_model": model, "nproc": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "hostname": os.uname().nodename}


LOOP_MODULES = ("rsi_attention", "rsi_data", "rsi_flops", "rsi_train", "rsi_launch", "eval_bpb")


def load_recipe(recipe_dir, sets):
    """Import recipe.py from recipe_dir. The loop's own modules are imported first and may not be shadowed."""
    rdir = Path(recipe_dir).resolve()
    files = sorted(str(f.relative_to(rdir)) for f in rdir.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    if files != sorted(RECIPE_FILES):
        raise SystemExit(f"a recipe directory holds exactly {list(RECIPE_FILES)} (the kept files); found {files}")
    clash = sorted(m for m in LOOP_MODULES if (rdir / f"{m}.py").exists() or (rdir / m).is_dir())
    if clash:
        raise SystemExit(f"the recipe directory may not contain the loop's modules: {clash}")
    import rsi_attention  # noqa: F401  (cached in sys.modules: a recipe's `import rsi_attention` gets this one)
    sys.path.insert(0, str(rdir))
    recipe = importlib.import_module("recipe")
    assert Path(sys.modules["rsi_attention"].__file__).resolve().parent == HERE, "rsi_attention was shadowed"
    opts = {}
    for item in sets:
        k, v = item.split("=", 1)
        if k not in recipe.OPTIONS:
            raise SystemExit(f"unknown recipe option {k!r}; recipe.OPTIONS has {sorted(recipe.OPTIONS)}")
        opts[k] = v
    return recipe, opts


def resolve_horizon(args, recipe, model, opts, f_tok, f_opt):
    """-> (plan, total_steps)."""
    if args.tokens:
        plan = recipe.plan(model, int(args.tokens), opts)
        return plan, max(1, int(args.tokens // plan["batch_tokens"]))
    if args.steps:
        B = 2 ** 19
        for _ in range(3):
            plan = recipe.plan(model, args.steps * B, opts)
            B = plan["batch_tokens"]
        return plan, args.steps
    D = args.target_flops / f_tok
    for _ in range(3):
        plan = recipe.plan(model, int(D), opts)
        D = args.target_flops / (f_tok + f_opt / plan["batch_tokens"])
    plan = recipe.plan(model, int(D), opts)
    return plan, max(1, int(D // plan["batch_tokens"]))


def run_probe(args, out, local):
    """Rank 0: probe in a fresh process on this rank's GPU (RSI_PROBE=1: attention recorded, no compile)."""
    path = out / "probe.json"
    argv = [a for a in sys.argv[1:]]
    env = dict(os.environ, RSI_PROBE="1", TORCHDYNAMO_DISABLE="1")
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
              "ROLE_RANK", "TORCHELASTIC_RUN_ID"):
        env.pop(k, None)
    if torch.cuda.is_available() and not args.cpu_test:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = vis.split(",")[local] if vis else str(local)
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), *argv, "--probe-only", str(path)], env=env,
                       capture_output=True, text=True)
    (out / "probe.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    if r.returncode != 0 or not path.exists():
        raise SystemExit(f"FLOP probe failed (rc={r.returncode}); see {out / 'probe.log'}")
    return path


def main():
    args = parse_args()
    assert sum(bool(x) for x in (args.target_flops, args.tokens, args.steps)) == 1, "give exactly one horizon"
    probe_only = bool(args.probe_only)
    ddp = int(os.environ.get("RANK", -1)) != -1 and not probe_only
    if ddp:
        import datetime
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    cuda = not (args.cpu_test or args.dry_run)
    if probe_only:
        cuda = not args.cpu_test
    device = torch.device("cuda", 0 if probe_only else local) if cuda else torch.device("meta" if args.dry_run else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    peak_mem = (lambda: torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else (lambda: 0.0)
    master = rank == 0
    out = Path(args.out_dir)
    if master:
        out.mkdir(parents=True, exist_ok=True)

    # ---------------- FLOP probe ----------------
    probe = None
    if not args.dry_run and not probe_only:
        if args.probe_json:
            probe_path = Path(args.probe_json)
        else:
            probe_path = out / "probe.json"
            if master:
                run_probe(args, out, local)
            if ddp:
                dist.barrier()
        probe = json.loads(probe_path.read_text())
        if not probe["ok"]:
            raise SystemExit(f"refused: the probe found ops it cannot count: {probe['uncountable_ops']}")

    recipe, opts = load_recipe(args.recipe_dir, args.set)
    recipe_hash = tree_hash(args.recipe_dir, RECIPE_FILES)
    import rsi_attention  # noqa: E402
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = recipe.build_model(args.depth, SEQ_LEN, VOCAB, opts, device)
    desc = recipe.describe(model)
    # stored parameters, counted by the loop: every tensor of the checkpoint (parameters and persistent buffers),
    # a tied table once
    stored = sum(v.numel() for v in {id(v): v for v in model.state_dict(keep_vars=True).values()}.values())
    T = SEQ_LEN
    f_tok = probe["flops_per_token"] if probe else None
    f_opt = probe["opt_flops_per_step"] if probe else None

    if probe_only:
        plan, total_steps = resolve_horizon(args, recipe, model, opts, 6 * desc["N"], 0)
        optimizer, schedule, knobs = recipe.make_optimizer(model, plan, total_steps, opts)
        schedule(0)
        import rsi_flops
        res = rsi_flops.probe(model, optimizer, VOCAB, T, device)
        res.update({"recipe": recipe_hash, "loop": tree_hash(HERE), "depth": args.depth, "opts": opts, "describe": desc,
                    "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else None})
        Path(args.probe_only).write_text(json.dumps(res, indent=1))
        return

    log_f = open(out / "train_log.jsonl", "a") if master else None

    def log(rec, echo=True):
        if master:
            rec = {"t": round(time.time() - T_PROCESS_START, 2), **rec}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if echo:
                print(json.dumps(rec), flush=True)

    # ---------------- horizon and plan ----------------
    if args.dry_run:
        assert not args.target_flops, "a dry run needs --tokens or --steps (the probe needs real tensors)"
    plan, total_steps = resolve_horizon(args, recipe, model, opts, f_tok, f_opt)
    B = int(plan["batch_tokens"])

    # ---------------- batch geometry ----------------
    dev_b = args.device_batch
    while dev_b > 1 and B % (dev_b * T * world) != 0:
        dev_b //= 2
    per_micro = dev_b * T * world
    assert B % per_micro == 0, (B, per_micro)
    accum = B // per_micro

    # ---------------- optimizer and schedules ----------------
    optimizer, schedule, knobs = recipe.make_optimizer(model, plan, total_steps, opts)
    raw_model = model
    if not args.no_compile and not args.dry_run:
        model = torch.compile(model, dynamic=False)

    host = host_info()
    tokens_total = total_steps * B
    plan_rec = {**plan, "describe": desc, "N": desc["N"], "stored_params": stored, "batch_tokens": B, "steps": total_steps,
                "tokens": tokens_total,
                "tokens_per_N": tokens_total / desc["N"], "accum": accum, "device_batch": dev_b,
                "flops_per_token": f_tok, "opt_flops_per_step": f_opt,
                "charged_flops": (f_tok * tokens_total + f_opt * total_steps) if probe else None}
    log({"event": "start", "args": vars(args), "opts": opts, "plan": plan_rec, "world": world,
         "fa3": rsi_attention.USE_FA3, "recipe": recipe_hash, "loop": tree_hash(HERE), "torch": torch.__version__,
         "host": host, "probe": {k: v for k, v in (probe or {}).items() if not k.startswith("per_op")}})

    if args.plan_only:
        (out / "plan.json").write_text(json.dumps({"plan": plan_rec, "opts": opts, "depth": args.depth,
                                                   "recipe": recipe_hash, "loop": tree_hash(HERE)}, indent=1))
        log({"event": "plan_only_done", "charged_flops": plan_rec["charged_flops"]})
        return

    if args.dry_run:
        steps_at = [min(total_steps - 1, int(round(f * total_steps))) for f in TRACE_FRACS]
        traces = {k: [float(fn(st)) for st in steps_at] for k, fn in sorted(knobs.items())}
        rec = {"plan": {"N": desc["N"], "d_model": desc.get("d_model"), "steps": total_steps, "tokens": tokens_total,
                        "batch_tokens": B}, "trace_fracs": TRACE_FRACS, "trace_steps": steps_at, "knobs": traces,
               "recipe": recipe_hash, "opts": opts, "depth": args.depth}
        (out / "knobs.json").write_text(json.dumps(rec, indent=1))
        log({"event": "dry_run_done", "knobs": len(traces)})
        return

    # ---------------- data ----------------
    rsi_data.EOT = BOS_ID
    loader = rsi_data.make_loader("bestfit", args.data_dir, dev_b, T, rank, world, args.data_seed, device,
                                  pattern=args.shard_glob, mix=8)
    dev = token_bytes = None
    if args.dev_bin:
        dev = rsi_data.load_shard(args.dev_bin)
        token_bytes = np.load(args.token_bytes)
    eval_steps = sorted({max(1, min(total_steps - 1, int(round(float(f) * total_steps))))
                         for f in args.eval_fracs.split(",") if f.strip()})

    step, tokens, smooth = 0, 0, None
    resumed = None
    if args.resume:
        rdir = Path(args.resume)
        mck = torch.load(rdir / "model.pt", map_location="cpu", weights_only=False)
        raw_model.load_state_dict(mck["model"])
        rck = torch.load(rdir / f"rank{rank}.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(rck["opt"])
        loader.load_state_dict(rck["loader"])
        x, y = rck["x"].to(device), rck["y"].to(device)
        meta = mck["meta"]
        assert meta["total_steps"] == total_steps and meta["batch_tokens"] == B, "resume with a different horizon"
        assert meta.get("recipe") == recipe_hash, "resume with a different recipe"
        step, tokens, smooth = meta["step"], meta["tokens"], meta["smooth"]
        resumed = meta
        log({"event": "resumed", "from": str(rdir), "step": step})
        del mck, rck
    else:
        x, y = next(loader)

    def save_resume():
        rdir, tmp = out / "resume", out / "resume.tmp"
        if master:
            tmp.mkdir(parents=True, exist_ok=True)
        if ddp:
            dist.barrier()
        torch.save({"opt": optimizer.state_dict(), "loader": loader.state_dict(), "x": x.cpu(), "y": y.cpu()},
                   tmp / f"rank{rank}.pt")
        if master:
            meta = {"step": step, "tokens": tokens, "smooth": smooth, "total_steps": total_steps, "batch_tokens": B,
                    "recipe": recipe_hash}
            torch.save({"model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, "meta": meta,
                        "args": vars(args)}, tmp / "model.pt")
        if ddp:
            dist.barrier()
        if master:
            import shutil
            if rdir.exists():
                shutil.rmtree(rdir)
            tmp.rename(rdir)
        if ddp:
            dist.barrier()

    def run_eval(tag, max_tokens):
        raw_model.eval()   # uncompiled: no recompiles for the eval batch shape
        t0 = time.time()
        max_windows = int(max_tokens // T) if max_tokens else 0
        r = eval_bpb.evaluate_stream(raw_model, dev, token_bytes, device, rank, world, batch=args.eval_batch,
                                     max_windows=max_windows)
        raw_model.train()
        res = {"event": "eval", "tag": tag, "step": step, "frac": round(step / total_steps, 4), "tokens": tokens,
               "dev_loss": r["nll_per_token"], "dev_bpb": r["bpb"], "dev_windows": r["windows"],
               "dev_scored_tokens": r["scored_tokens"], "dev_bytes": r["scored_bytes"], "dev_protocol": r["protocol"],
               "eval_sec": round(time.time() - t0, 1)}
        log(res)
        return res

    ckpt_steps = set()
    if args.ckpt_every_frac > 0:
        k = 1
        while k * args.ckpt_every_frac < 1.0:
            ckpt_steps.add(int(round(k * args.ckpt_every_frac * total_steps)))
            k += 1
    t_loop = time.time()
    t_first_step_end, steps_proc, tokens_at_first = None, 0, 0
    nonfinite = False
    while step < total_steps:
        if args.max_steps and steps_proc >= args.max_steps:
            break
        schedule(step)
        for micro in range(accum):
            loss = model(x, y)
            (loss / accum).backward()
            x, y = next(loader)
        optimizer.step()
        model.zero_grad(set_to_none=True)
        step += 1
        tokens += B
        steps_proc += 1
        if steps_proc == 1:
            sync()
            t_first_step_end = time.time()
            tokens_at_first = tokens
            gc.collect(); gc.freeze(); gc.disable()
        if step % args.log_every == 0 or step <= 3 or step == total_steps:
            lv = loss.item()
            if not math.isfinite(lv):
                nonfinite = True
            smooth = lv if smooth is None else 0.9 * smooth + 0.1 * lv
            el = time.time() - t_first_step_end if t_first_step_end else 0
            steady_tps = (tokens - tokens_at_first) / el if el > 0 and steps_proc > 1 else 0
            log({"step": step, "frac": round(step / total_steps, 4), "loss": round(lv, 4), "smooth": round(smooth, 4),
                 "lr0": optimizer.param_groups[0]["lr"], "tok_s": int(steady_tps),
                 "mfu": round(100 * steady_tps * (f_tok + f_opt / B) / (BF16_PEAK * world), 2),
                 "mem_gib": round(peak_mem(), 1)}, echo=(step % (args.log_every * 10) == 0 or step <= 3))
            if nonfinite:
                log({"event": "nonfinite_loss", "step": step})
                break
        if dev is not None and step in eval_steps:
            run_eval(f"frac{step / total_steps:.3f}", args.eval_tokens)
        if step in ckpt_steps:
            t_c = time.time()
            save_resume()
            log({"event": "checkpoint", "step": step, "sec": round(time.time() - t_c, 1)})
        if step % 5000 == 0:
            gc.collect()

    sync()
    t_train_end = time.time()
    steady = t_train_end - (t_first_step_end or t_train_end)
    charged = f_tok * tokens + f_opt * step
    summary = {"event": "train_end", "steps": step, "steps_planned": total_steps, "tokens": tokens,
               "complete": step == total_steps and not nonfinite, "nonfinite": nonfinite, "depth": args.depth,
               "N": desc["N"], "describe": desc, "batch_tokens": B, "opts": opts, "recipe": recipe_hash,
               "loop": tree_hash(HERE), "flops_per_token": f_tok, "opt_flops_per_step": f_opt,
               "charged_flops": charged, "startup_sec": round(t_loop - T_PROCESS_START, 1),
               "first_step_sec": round((t_first_step_end or t_train_end) - t_loop, 1), "steady_sec": round(steady, 1),
               "steady_tok_s": int((tokens - tokens_at_first) / max(1e-9, steady)),
               "resumed_from_step": resumed["step"] if resumed else None,
               "peak_mem_gib": round(peak_mem(), 1), "world": world, "gpu": host["gpu"],
               "dmi_product_name": host["dmi_product_name"], "cpu_hypervisor_flag": host["cpu_hypervisor_flag"],
               "seed": args.seed, "data_seed": args.data_seed}
    summary["mfu"] = round(100 * summary["steady_tok_s"] * (f_tok + f_opt / B) / (BF16_PEAK * world), 2)
    if dev is not None and not nonfinite:
        summary.update({k: v for k, v in run_eval("final", args.final_eval_tokens).items()
                        if k.startswith("dev_") or k == "eval_sec"})
    t_eval_end = time.time()
    if not args.no_save and master:
        sd = {k: v.detach().to("cpu") for k, v in raw_model.state_dict().items()}
        torch.save({"state_dict": sd, "depth": args.depth, "opts": opts, "recipe": recipe_hash, "step": step,
                    "tokens": tokens}, out / "model.pt")
    t_end = time.time()
    summary.update({"save_sec": round(t_end - t_eval_end, 1), "total_sec": round(t_end - T_PROCESS_START, 1)})
    log(summary)
    if master:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if ddp and not master:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
