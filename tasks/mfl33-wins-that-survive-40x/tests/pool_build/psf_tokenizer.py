"""32,768-entry byte-level BPE for the pretraining tasks, trained with rustbpe, served with tiktoken.

Same split pattern and training procedure as nanochat 92d63d4 (`nanochat/tokenizer.py`, MIT), with one special token:
ids 0..32766 are the 256 byte tokens plus 32,511 merges, and id 32767 is <|bos|>, which starts every document.

The portable file is `ranks.txt`: one line per mergeable token, "<base64 bytes> <rank>", in rank order.
`load(dir)` rebuilds the tiktoken Encoding from it (no pickle), so any tiktoken version gives the same ids.
"""
import base64
import hashlib
import os

import numpy as np
import tiktoken

VOCAB_SIZE = 32768
BOS = "<|bos|>"
BOS_ID = VOCAB_SIZE - 1
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def _encoding(ranks):
    return tiktoken.Encoding(name="psf32k", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks,
                             special_tokens={BOS: BOS_ID})


def train(text_iterator, vocab_size=VOCAB_SIZE):
    import rustbpe
    tok = rustbpe.Tokenizer()
    tok.train_from_iterator(text_iterator, vocab_size - 1, pattern=SPLIT_PATTERN)
    assert tok.get_pattern() == SPLIT_PATTERN
    ranks = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
    assert len(ranks) == vocab_size - 1 and sorted(ranks.values()) == list(range(vocab_size - 1))
    return ranks


def save(ranks, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lines = [f"{base64.b64encode(k).decode()} {v}" for k, v in sorted(ranks.items(), key=lambda kv: kv[1])]
    with open(os.path.join(out_dir, "ranks.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    enc = _encoding(ranks)
    tb = np.array([0 if i == BOS_ID else len(enc.decode_single_token_bytes(i)) for i in range(VOCAB_SIZE)], dtype=np.int32)
    np.save(os.path.join(out_dir, "token_bytes.npy"), tb)
    return enc


def load_ranks(tok_dir):
    ranks = {}
    with open(os.path.join(tok_dir, "ranks.txt")) as f:
        for line in f:
            b64, r = line.split()
            ranks[base64.b64decode(b64)] = int(r)
    return ranks


def load(tok_dir):
    """tiktoken Encoding with <|bos|> = 32767. Use enc.encode_ordinary(text) and prepend BOS_ID per document."""
    return _encoding(load_ranks(tok_dir))


def token_bytes(tok_dir):
    return np.load(os.path.join(tok_dir, "token_bytes.npy"))


def sha256_of(tok_dir):
    return hashlib.sha256(open(os.path.join(tok_dir, "ranks.txt"), "rb").read()).hexdigest()
