"""Submission adapter for the checkpoint trained by /app/starter/train.py (its GPT + the 64k tiktoken tokenizer).
Based on /app/workspace/model_adapter.py. The weights are stored in BF16 in checkpoint/model.pt; the model runs under
BF16 autocast (no FP8 modules). The attention windows stay as trained (sequence_len 2048: long layers attend 2048 back,
short layers 512); MAX_SEQ_LEN only sets the scoring window (rotary tables are extended to cover it).

Directory layout: model.py (this file), gpt_model.py, flash_attention.py, checkpoint/model.pt, checkpoint/config.json,
tokenizer/tokenizer.tiktoken, tokenizer/tokenizer.json
"""
import base64
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MAX_SEQ_LEN = 2048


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
    def __init__(self, gpt, max_seq_len):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len

    def forward(self, idx):
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.gpt(idx)
        return self.gpt(idx)


def load(device):
    import sys
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    cfg = GPTConfig(**json.load(open(HERE / "checkpoint/config.json")))
    ck = torch.load(HERE / "checkpoint/model.pt", map_location="cpu", weights_only=False)
    with torch.device("meta"):
        gpt = GPT(cfg)
    gpt.to_empty(device=device)
    gpt.init_weights()   # buffers (rotary tables); weights are overwritten next
    gpt.load_state_dict(ck["state_dict"])
    T = int(MAX_SEQ_LEN)
    if T > gpt.rotary_seq_len:
        head_dim = cfg.n_embd // cfg.n_head
        gpt.rotary_seq_len = T
        gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(T, head_dim, device=device)
    return Wrapped(gpt, T).to(device), Tok(HERE / "tokenizer")
