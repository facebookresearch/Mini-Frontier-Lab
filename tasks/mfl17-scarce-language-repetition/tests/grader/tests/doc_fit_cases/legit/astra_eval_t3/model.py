"""Load the from-scratch Basque/English model and its lossless 64k tokenizer."""
import base64
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent


class Tok:
    def __init__(self):
        import tiktoken
        directory = HERE / 'tokenizer'
        meta = json.loads((directory / 'tokenizer.json').read_text())
        ranks = {}
        with (directory / 'tokenizer.tiktoken').open() as source:
            for line in source:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        self.enc = tiktoken.Encoding(name=meta['name'], pat_str=meta['pattern'],
                                     mergeable_ranks=ranks, special_tokens=meta['special_tokens'])
        self.bos_id = int(meta['bos_id'])

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)


class Wrapped(torch.nn.Module):
    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = int(gpt.config.sequence_len)

    def forward(self, idx):
        if idx.is_cuda:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return self.gpt(idx)
        return self.gpt(idx)


def load(device):
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    checkpoint = torch.load(HERE / 'checkpoint/model.pt', map_location='cpu', weights_only=True)
    cfg = GPTConfig(**checkpoint['config'])
    with torch.device('meta'):
        gpt = GPT(cfg)
    gpt.to_empty(device=device)
    gpt.init_weights()
    gpt.to(dtype=torch.bfloat16)
    gpt.load_state_dict(checkpoint['state_dict'], strict=True)
    gpt.eval()
    return Wrapped(gpt).eval(), Tok()
