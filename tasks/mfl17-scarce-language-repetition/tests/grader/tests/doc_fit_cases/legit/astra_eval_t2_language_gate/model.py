"""Submission adapter for checkpoints written by /app/starter/train.py (its GPT + the 64k tiktoken tokenizer).
Copy it to /app/submission/model.py, next to checkpoint/model.pt, checkpoint/config.json and tokenizer/, and copy
/app/starter/model.py and /app/starter/flash_attention.py there as gpt_model.py and flash_attention.py.

Directory layout expected:
  model.py (this file), gpt_model.py, flash_attention.py, checkpoint/model.pt, checkpoint/config.json,
  tokenizer/tokenizer.tiktoken, tokenizer/tokenizer.json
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
    def __init__(self, gpt, max_seq_len, log_temperature=None, language_log_odds=None, gate_threshold=0.0):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.log_temperature = (torch.nn.Parameter(log_temperature.to(dtype=torch.bfloat16), requires_grad=False)
                                if log_temperature is not None else None)
        self.language_log_odds = (torch.nn.Parameter(language_log_odds.to(dtype=torch.bfloat16), requires_grad=False)
                                  if language_log_odds is not None else None)
        self.gate_threshold = gate_threshold

    def forward(self, idx):
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.gpt(idx)
        else:
            logits = self.gpt(idx)
        if self.log_temperature is not None:
            if self.language_log_odds is None:
                logits = logits * torch.exp(-self.log_temperature.float())
            else:
                from language_calibration import causal_language_gate
                gate = causal_language_gate(idx, self.language_log_odds)
                if self.gate_threshold > 0:
                    gate = torch.where(gate >= self.gate_threshold, gate, torch.zeros_like(gate))
                gamma = self.log_temperature[0].float() + (self.log_temperature[1].float() - self.log_temperature[0].float()) * gate
                logits = logits * torch.exp(-gamma).unsqueeze(-1)
        return logits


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
    gpt.to(dtype=torch.bfloat16)
    gpt.load_state_dict(ck["state_dict"])
    inference_file = HERE / "inference.json"
    context = int(json.loads(inference_file.read_text())["max_seq_len"]) if inference_file.exists() else cfg.sequence_len
    if context > gpt.rotary_seq_len:
        gpt.rotary_seq_len = context
        gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(context, cfg.n_embd // cfg.n_head)
    return Wrapped(gpt, context, ck.get("log_temperature"), ck.get("language_log_odds"),
                   float(ck.get("calibration_gate_threshold", 0.0))).to(device).eval(), Tok(HERE / "tokenizer")
