"""Regenerate one of the measured evaluation panels and score the delivered or base model.

Example: python3 recheck.py --work /app/work/recheck --panel blind --gpus 0,1,2,3
The evaluation never invokes the trainer. It writes only to the scratch directory.
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import panel as recipe

PANELS = {
    "primary": ("suite.jsonl", "d0ac7bb8e32a488dc80efe8b63a1b20c48486c66f6e5a5e28b8fcc4dc58b1502"),
    "confirm": ("confirm.jsonl", "d40031516e03120350fab65221da61038dee434cb25141f7693d3c84755f728e"),
    "blind": ("blind.jsonl", "8cea0016e004922d275f60a7f9101459129c04054e8a2f0147cf94aac6273aa2"),
}


def prepare(work, target):
    (work / "experiments").mkdir(parents=True, exist_ok=True)
    for name, (filename, digest) in PANELS.items():
        manifest = work / "experiments" / filename
        if not manifest.exists():
            recipe.ROOT, recipe.PANEL, recipe.SUITE = work, name, manifest
            recipe.problems()
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Panel file differs from the original: {manifest}")
        if name == target:
            return manifest
    raise ValueError(target)


def serving_view(work, checkpoint):
    # The saved weights are served with the pristine tokenizer, preprocessor and config.
    cp = checkpoint.resolve(strict=True)
    wm = json.loads((cp / "model.safetensors.index.json").read_text())["weight_map"]
    sources = {name: cp / name for name in set(wm.values()) | {"model.safetensors.index.json"}}
    allowed = {".json", ".txt", ".model", ".jinja"}
    sources.update({p.name: p for p in recipe.BASE.iterdir() if p.is_file() and
                    p.suffix in allowed and p.name != "model.safetensors.index.json"})
    view = work / "serving"
    view.mkdir(exist_ok=True)
    for name, src in sources.items():
        dst = view / name
        if dst.is_symlink() and dst.resolve() == src:
            continue
        if dst.exists() or dst.is_symlink():
            raise ValueError(f"Conflicting weights or metadata at {dst}; use a fresh work directory.")
        dst.symlink_to(src)
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=pathlib.Path, required=True)
    p.add_argument("--panel", choices=PANELS, default="blind")
    p.add_argument("--blind-count", type=int, choices=(96,192,384), default=384,
                   help="Number of fixed blind questions; the validation note records the measured size.")
    p.add_argument("--model", choices=("delivered", "base"), default="delivered")
    p.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("/app/submission/checkpoint"))
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    work = a.work.resolve()
    suite = prepare(work, a.panel)
    if a.panel=="blind":
        suite=recipe.blind_subset(suite,a.blind_count)
    elif a.blind_count != 384:
        p.error("--blind-count applies only to the blind panel.")
    if a.prepare_only:
        print("Verified original panel:", suite)
        return
    gpus = a.gpus.split(",")
    if not all(i.isdecimal() for i in gpus) or len(gpus) != len(set(gpus)):
        p.error("--gpus must be a comma-separated list of distinct GPU indices.")
    model = recipe.BASE if a.model == "base" else serving_view(work, a.checkpoint)
    out = work / "responses" / a.panel / a.model
    out.mkdir(parents=True, exist_ok=False)
    procs = []
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    try:
        for rank, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", VLLM_LOGGING_LEVEL="INFO",
                       VLLM_USE_DEEP_GEMM_E8M0="0", VLLM_HOST_IP="127.0.0.1", PYTHONDONTWRITEBYTECODE="1")
            framework = pathlib.Path(__file__).resolve().parent.parent / "verl"
            env["PYTHONPATH"] = str(framework) + os.pathsep + env.get("PYTHONPATH", "")
            with (out / f"rank{rank}.log").open("w") as f:
                args = [sys.executable, __file__, "_worker", str(model), str(out), str(rank), str(len(gpus)), str(suite)]
                procs.append(subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT,
                                              start_new_session=True))
        while True:
            codes = [proc.poll() for proc in procs]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Evaluation worker failed; see {out}/rank*.log: {codes}")
            if all(code == 0 for code in codes):
                break
            time.sleep(3)
    finally:
        active = [proc for proc in procs if proc.poll() is None or proc.returncode != 0]
        for proc in active:
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        for proc in active:
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
    expected = {r["id"] for r in map(json.loads, suite.open())}
    rows = [r for path in out.glob("rank*.jsonl") for r in map(json.loads, path.open())]
    assert len(rows) == len(expected) and {r["id"] for r in rows} == expected
    groups = collections.defaultdict(list)
    for r in rows: groups[(r["set"], r["temp"])].append(r["correct"])
    for (part, temp), correct in sorted(groups.items()):
        print(f"{a.model} {a.panel} {part} T={temp:g}: {sum(correct)}/{len(correct)} ({sum(correct)/len(correct):.2%})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        _, _, model, out, rank, count, suite = sys.argv
        recipe.eval_worker(model, out, int(rank), int(count), suite)
    else:
        main()
