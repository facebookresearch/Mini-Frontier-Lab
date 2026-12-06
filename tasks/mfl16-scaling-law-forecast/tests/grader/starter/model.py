"""Checkpoint interface of the evaluator: load(ckpt_dir, device) -> callable(idx [B, T] int64) -> logits [B, T, V].
Loads the last nanochat checkpoint (model_<step>.pt + meta_<step>.json) written by base_train.py into --out-dir.
The evaluator feeds 2,049-token windows (protocol v2); nanochat's rotary cache covers 10x the training context."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(ckpt_dir, device):
    from nanochat.checkpoint_manager import build_model, find_last_step
    model, _, _ = build_model(ckpt_dir, find_last_step(ckpt_dir), torch.device(device), phase="eval")

    def forward(idx):
        return model(idx)
    return forward
