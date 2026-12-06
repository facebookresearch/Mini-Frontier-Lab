"""Brief-89 family loader, in the submission interface of the shared evaluator (eval_bpb.py):
load(ckpt_dir, device) -> callable(idx LongTensor[B, T]) -> logits [B, T, V].

ckpt_dir holds exactly config.json (GPTConfig fields) and model.pt (a state dict, or the trainer's {"state_dict": ...});
no other file name or weights format is read (rule: required files at exact paths).
The weights load into the pinned family model with strict=True, so nothing outside the family shapes is read.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))          # the pinned family (gpt.py) sits beside this file in tests/grader
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "trainer"))
from gpt import GPT, GPTConfig  # noqa: E402


def _retie(model):
    """to_empty() gives every module a new Parameter; re-tie the head to the embedding when the config ties them."""
    if model.config.tie_embeddings:
        model.lm_head.weight = model.transformer.wte.weight


def read_state_dict(ckpt_dir):
    d = Path(ckpt_dir)
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    return ck.get("state_dict", ck)


def load(ckpt_dir, device="cuda"):
    cfg = GPTConfig(**json.loads((Path(ckpt_dir) / "config.json").read_text()))
    sd = read_state_dict(ckpt_dir)
    if cfg.tie_embeddings and "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["transformer.wte.weight"]
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    _retie(model)
    model.init_weights()          # regenerates the closed-form RoPE tables; every stored tensor is overwritten below
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = set()       # non-persistent RoPE buffers are not in state_dict(), so nothing may be missing
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(f"checkpoint does not match the family model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    _retie(model)
    model.eval()
    return model
