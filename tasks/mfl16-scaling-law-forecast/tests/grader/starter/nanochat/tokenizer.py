"""Tokenizer shim (local change): the fixed 32,768-entry BPE (psf_tokenizer), instead of nanochat's own.
<|bos|> = 32767 starts every document. The directory comes from $PSF_TOKENIZER_DIR (default /data/tokenizer_v1)."""
import os

import numpy as np
import torch

from nanochat import psf_tokenizer as T


class Tokenizer:
    def __init__(self, tok_dir):
        self.enc = T.load(tok_dir)
        self.tok_dir = tok_dir

    def get_vocab_size(self):
        return T.VOCAB_SIZE

    def get_bos_token_id(self):
        return T.BOS_ID

    def encode(self, text, prepend=None):
        ids = self.enc.encode_ordinary(text)
        return ([T.BOS_ID] + ids) if prepend is not None else ids

    def decode(self, ids):
        return self.enc.decode(list(ids))


def _dir():
    return os.environ.get("PSF_TOKENIZER_DIR", "/data/tokenizer_v1")


def get_tokenizer():
    return Tokenizer(_dir())


def get_token_bytes(device="cpu"):
    return torch.tensor(np.load(os.path.join(_dir(), "token_bytes.npy")), dtype=torch.int32, device=device)
