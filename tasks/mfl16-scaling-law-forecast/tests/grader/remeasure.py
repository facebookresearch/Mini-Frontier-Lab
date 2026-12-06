#!/usr/bin/env python3
"""Re-measure FLOPs per token of a model the grader trained, independently of the submitted trainer's probe.

Loads the run's final checkpoint through the task's trusted loader (nanochat.checkpoint_manager.build_model with the
submission's gpt.py) and counts one forward+backward on a 2,048-token sequence with the launcher's psf_flops (torch
FlopCounterMode plus the flash-attention call recorder). Run by grade.py as the unprivileged user on one GPU; prints
one JSON line. grade.py fails the run if this exceeds the probe's FLOPs/token by more than 1%.

    python3 remeasure.py --train-dir TRAIN --ckpt-dir RUN --launcher-dir LAUNCHER
"""
import argparse
import json
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--launcher-dir", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.launcher_dir)
    sys.path.insert(0, a.train_dir)
    from psf_flops import measure_step_flops
    import nanochat.flash_attention as fa
    from nanochat.checkpoint_manager import build_model, find_last_step
    device = torch.device("cuda", 0)
    model, _, meta = build_model(a.ckpt_dir, find_last_step(a.ckpt_dir), device, phase="train")
    seq = int(meta.get("model_config", {}).get("sequence_len", 2048))
    idx = torch.randint(0, 32767, (1, seq), device=device)
    idx[:, 0] = 32767
    r = measure_step_flops(model, idx, torch.roll(idx, -1, 1), fa.flash_attn)
    print(json.dumps({"flops_per_token": r["flops_per_token"], "non_aten_ops": r["non_aten_ops"], "seq": seq}))


if __name__ == "__main__":
    main()
