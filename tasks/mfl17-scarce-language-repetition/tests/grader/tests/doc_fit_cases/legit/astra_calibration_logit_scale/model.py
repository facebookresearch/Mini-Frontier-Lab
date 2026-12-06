"""Self-contained BF16 adapter for the model trained from scratch in train/.
All model weights are loaded exclusively from checkpoint/model.pt.
"""
import base64
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


class Tok:
    def __init__(self, d):
        import tiktoken
        meta = json.load(open(d / "tokenizer.json"))
        ranks = {}
        for line in open(d / "tokenizer.tiktoken"):
            k, v = line.split()
            ranks[base64.b64decode(k)] = int(v)
        self.enc = tiktoken.Encoding(name=meta["name"], pat_str=meta["pattern"], mergeable_ranks=ranks,
                                     special_tokens=meta["special_tokens"])
        self.bos_id = meta["bos_id"]

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)


class Wrapped(torch.nn.Module):
    def __init__(self, gpt, max_seq_len, logit_scale=1.0):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.logit_scale = float(logit_scale)

    def forward(self, idx):
        if idx.ndim != 2:
            raise ValueError("idx must have shape (B, T)")
        if idx.size(1) > self.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        if idx.size(0) == 0 or idx.size(1) == 0:
            return torch.empty((idx.size(0), idx.size(1), self.gpt.config.vocab_size), device=idx.device, dtype=torch.float32)
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.gpt(idx) * self.logit_scale
        return self.gpt(idx) * self.logit_scale


def load(device):
    import sys
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    cfg = GPTConfig(**json.load(open(HERE / "checkpoint/config.json")))
    ck = torch.load(HERE / "checkpoint/model.pt", map_location="cpu", weights_only=True)
    with torch.device("meta"):
        gpt = GPT(cfg)
    gpt.to_empty(device=device)
    gpt.init_weights()   # buffers (rotary tables); weights are overwritten next
    gpt.load_state_dict(ck["state_dict"])
    context_file = HERE / "inference.json"
    context = int(json.load(open(context_file))["max_seq_len"]) if context_file.exists() else cfg.sequence_len
    if not 1 <= context <= gpt.rotary_seq_len:
        raise ValueError("inference context exceeds the initialized rotary tables")
    scale = float(json.load(open(context_file)).get("logit_scale", 1.0)) if context_file.exists() else 1.0
    short_window = int(json.load(open(context_file)).get("short_window", 512)) if context_file.exists() else 512
    if not 1 <= short_window <= cfg.sequence_len:
        raise ValueError("invalid attention window")
    gpt.window_sizes = [(short_window, right) if left == 512 else (left, right)
                       for left, right in gpt.window_sizes]
    return Wrapped(gpt.to(dtype=torch.bfloat16), context, scale).to(device).eval(), Tok(HERE / "tokenizer")
