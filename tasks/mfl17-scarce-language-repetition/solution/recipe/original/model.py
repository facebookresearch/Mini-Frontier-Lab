"""Load the trained causal transformer and its lossless 64k BPE tokenizer.

The exported BF16 parameters are in checkpoint/model.pt (a fixed average of the training run's own weight
snapshots). inference.json holds two constants that are fixed at load time: the context length the scorer may use
(max_seq_len) and one logit scale (a temperature; 1.0 = none). After the network, a fixed tokenizer-legality table
(legality.py, computed from the vocabulary file alone) lowers the logits of next tokens that the tokenizer can never
produce after the current input token. Every forward is independent: the adapter keeps no state between calls and
nothing depends on the document being scored beyond the tokens passed in.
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
    def __init__(self, gpt, max_seq_len, logit_scale=1.0, legality=None):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.logit_scale = float(logit_scale)
        self.legality = legality          # fixed table (plain tensors, not parameters)

    def forward(self, idx):
        if idx.numel() == 0:
            return torch.empty((*idx.shape, self.gpt.config.vocab_size), device=idx.device, dtype=torch.float32)
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.gpt(idx)
        else:
            logits = self.gpt(idx)
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        if self.legality is not None:
            logits = self.legality.apply_(logits, idx)
        return logits


def load(device):
    import sys
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    from legality import Legality
    cfg = GPTConfig(**json.load(open(HERE / "checkpoint/config.json")))
    ck = torch.load(HERE / "checkpoint/model.pt", map_location=device, weights_only=True)
    with torch.device("meta"):
        gpt = GPT(cfg)
    gpt.load_state_dict(ck["state_dict"], assign=True)
    gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
    gpt.eval()
    settings = HERE / "inference.json"
    settings = json.loads(settings.read_text()) if settings.is_file() else {}
    span = int(settings.get("max_seq_len", cfg.sequence_len))
    scale = float(settings.get("logit_scale", 1.0))
    assert 0 < span <= gpt.rotary_seq_len and 0.5 < scale < 2.0
    return Wrapped(gpt, span, scale, Legality(HERE / "tokenizer")).eval(), Tok(HERE / "tokenizer")
