#!/usr/bin/env python3
"""Public development evaluator with dense depth-runtime options."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from qwen_dense_depth.driver import configure_runtime_environment, model_overrides, server_extra_flags


ROOT = Path(__file__).resolve().parent
EVALUATOR_MANIFEST_SHA256 = "fcb2cdddd0b5cba101d13bd80117eb0ef46b5722fb1c53d81b9a873774ec0bca"


def verify_evaluator():
    root = ROOT / "evaluator_v2"
    raw = (root / "MANIFEST.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != EVALUATOR_MANIFEST_SHA256:
        raise ValueError("Frozen evaluator manifest hash changed")
    for rel, spec in json.loads(raw)["files"].items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Unsafe evaluator manifest path")
        data = (root / rel).read_bytes()
        if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("Frozen evaluator bytes changed: " + rel)
    return root


def forwarded_arguments(args):
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--depth-mode", choices=("adaptive", "off", "deep"), default="adaptive")
    own.add_argument("--trace-capacity", type=int, default=20_000_000)
    own.add_argument("--active-sequences", type=int, default=4)
    options, forwarded = own.parse_known_args(args)
    overrides = model_overrides(options.depth_mode, max_trace_records=options.trace_capacity)
    if any(a == "--overrides" or a.startswith("--overrides=") for a in forwarded):
        raise ValueError("Use --depth-mode; this wrapper supplies the exact architecture/runtime overrides")
    if not 1 <= options.active_sequences <= 4:
        raise ValueError("Initial dense TP1 server supports one to four active sequences")
    return forwarded + ["--overrides", json.dumps(overrides, separators=(",", ":"))], options.active_sequences


def main():
    root = verify_evaluator()
    configure_runtime_environment()
    forwarded, active_sequences = forwarded_arguments(sys.argv[1:])
    spec = importlib.util.spec_from_file_location("frozen_qwen_dev_evaluator", root / "gen_qwen.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    original = evaluator.g.start_servers

    def start_servers(*args, extra=None, **kwargs):
        if kwargs.get("prefix_caching") is not False:
            raise ValueError("The frozen evaluator must disable native prefix caching")
        positional = list(args)
        if len(positional) != 7 or "max_seqs" in kwargs:
            raise ValueError("Frozen start_servers signature changed")
        positional[6] = active_sequences
        return original(*positional, extra=list(extra or []) + server_extra_flags(), **kwargs)

    evaluator.g.start_servers = start_servers
    old_argv = sys.argv
    try:
        sys.argv = [str(root / "gen_qwen.py"), *forwarded]
        evaluator.main()
    finally:
        evaluator.g.start_servers = original
        sys.argv = old_argv


if __name__ == "__main__":
    main()
