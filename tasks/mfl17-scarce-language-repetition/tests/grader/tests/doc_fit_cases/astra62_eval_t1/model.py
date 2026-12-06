"""BF16 bilingual causal language model and its document tokenizer."""
import base64
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


class Tok:
    def __init__(self, directory):
        import tiktoken
        meta = json.loads((directory / "tokenizer.json").read_text())
        ranks = {}
        with (directory / "tokenizer.tiktoken").open() as f:
            for line in f:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        self.enc = tiktoken.Encoding(name=meta["name"], pat_str=meta["pattern"], mergeable_ranks=ranks,
                                     special_tokens=meta["special_tokens"])
        self.bos_id = meta["bos_id"]

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)


class Wrapped(torch.nn.Module):
    def __init__(self, gpt, bos):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = 8192
        self.bos = bos

    def _window(self, idx):
        length = idx.size(1)
        padded_length = max(128, ((length+63)//64)*64)
        inputs = torch.nn.functional.pad(idx, (0, padded_length-length)) if padded_length > length else idx
        cu = None
        if length > 1 and (idx[:, 1:] == self.bos).any():
            starts = inputs == self.bos
            starts[:, 0] = True
            positions = starts.flatten().nonzero().flatten().to(torch.int32)
            cu = torch.cat((positions, positions.new_tensor([inputs.numel()])))
        logits, features = self.gpt(inputs, cu_seqlens=cu, return_features=True)
        return logits[:, :length], features[:, :length]

    def neural_features(self, idx):
        # Fixed window starts depend only on position. The transformer stays within its
        # training horizon. The continuation distributions can use the entire prefix.
        batch, length = idx.shape
        horizon = self.gpt.config.sequence_len
        if length <= horizon:
            return self._window(idx)
        stride = horizon // 4
        first_logits, first_hidden = self._window(idx[:, :horizon])
        logits = first_logits.new_empty((batch, length, first_logits.size(-1)))
        hidden = first_hidden.new_empty((batch, length, first_hidden.size(-1)))
        logits[:, :horizon] = first_logits
        hidden[:, :horizon] = first_hidden
        del first_logits, first_hidden
        for new in range(horizon, length, stride):
            start = new - (horizon-stride)
            stop = min(new+stride, length)
            z, h = self._window(idx[:, start:stop])
            logits[:, new:stop] = z[:, new-start:]
            hidden[:, new:stop] = h[:, new-start:]
        return logits, hidden

    def _batch(self, idx):
        from context_predictions import predict
        logits, features = self.neural_features(idx)
        return predict(logits, features, idx, self.bos)

    def forward(self, idx):
        if idx.numel() == 0:
            return torch.empty((*idx.shape, self.gpt.config.vocab_size), dtype=torch.float32, device=idx.device)
        padded_length = max(128, ((idx.size(1)+63)//64)*64)
        rows = max(1, 16384//padded_length)
        if idx.size(0) <= rows:
            return self._batch(idx)
        return torch.cat([self._batch(part) for part in idx.split(rows)], dim=0)


def load(device):
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    cfg = GPTConfig(**json.loads((HERE / "checkpoint/config.json").read_text()))
    with torch.device("meta"):
        gpt = GPT(cfg).to(dtype=torch.bfloat16)
    gpt.to_empty(device=device)
    gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
    checkpoint = torch.load(HERE / "checkpoint/model.pt", map_location="cpu", mmap=True, weights_only=True)
    gpt.load_state_dict(checkpoint["state_dict"])
    tokenizer = Tok(HERE / "tokenizer")
    return Wrapped(gpt, tokenizer.bos_id).eval(), tokenizer
