"""Pluggable n-gram decontamination for the SFT data builder.

Defaults (overridable with --decon_plugin FILE.py defining `normalize` and/or `hash_ngram`):
  normalize(text) -> list[str]: NFKC, lowercase, every char failing str.isalnum() -> space,
                                split on whitespace (non-ASCII letters/digits are kept).
  hash_ngram(tokens) -> int:    unsigned 64-bit int = big-endian blake2b(digest_size=8) of
                                UTF-8 ' '.join(tokens).

Rule (applied to every paragraph of every message; paragraphs = split on blank lines):
  drop the row if any paragraph has >= 50% of its 13-gram start positions in the denylist, or the
  paragraph contains >= 2 distinct denylisted 8-grams.

Denylist file: one hash per line (decimal, or hex with 0x prefix; '#' comments allowed), or a
.npy array of uint64. The same set is queried for 13-gram and 8-gram hashes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import unicodedata
from typing import Callable, List, Optional, Sequence, Set, Tuple

_PARA_SPLIT = re.compile(r"\n\s*\n")


def normalize(text: str) -> List[str]:
    t = unicodedata.normalize("NFKC", text).lower()
    # "non-alphanumeric" uses str.isalnum() so non-ASCII letters/digits are kept.
    t = "".join(ch if ch.isalnum() else " " for ch in t)
    return t.split()


def hash_ngram(tokens: Sequence[str]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest(), "big")


def load_plugin(path: Optional[str]) -> Tuple[Callable, Callable]:
    """Return (normalize, hash_ngram), overriding defaults with functions defined in `path`."""
    if not path:
        return normalize, hash_ngram
    spec = importlib.util.spec_from_file_location("sft_decon_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return getattr(mod, "normalize", normalize), getattr(mod, "hash_ngram", hash_ngram)


def load_denylist(path: str) -> Set[int]:
    if path.endswith(".npy"):
        import numpy as np

        arr = np.load(path)
        return set(int(x) for x in arr.astype("uint64").tolist())
    out: Set[int] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            out.add(int(line, 16) if line.lower().startswith("0x") else int(line))
    return out


def paragraphs(text: str) -> List[str]:
    return [p for p in _PARA_SPLIT.split(text) if p.strip()]


def check_messages(
    messages: Sequence[dict],
    deny: Set[int],
    norm_fn: Callable = normalize,
    hash_fn: Callable = hash_ngram,
    n_big: int = 13,
    big_frac: float = 0.5,
    n_small: int = 8,
    small_min: int = 2,
) -> Optional[dict]:
    """Return None if clean, else a dict describing the first offending paragraph."""
    for mi, m in enumerate(messages):
        for pi, para in enumerate(paragraphs(m["content"])):
            toks = norm_fn(para)
            n = len(toks)
            if n >= n_big:
                pos = n - n_big + 1
                hits = sum(1 for i in range(pos) if hash_fn(toks[i : i + n_big]) in deny)
                if hits and hits / pos >= big_frac:
                    return {"message": mi, "paragraph": pi, "rule": f"{n_big}gram_frac", "hits": hits, "positions": pos}
            if n >= n_small:
                found = set()
                for i in range(n - n_small + 1):
                    h = hash_fn(toks[i : i + n_small])
                    if h in deny:
                        found.add(h)
                        if len(found) >= small_min:
                            return {"message": mi, "paragraph": pi, "rule": f"{n_small}gram_count", "hits": len(found)}
    return None


def denylist_for_texts(texts: Sequence[str], ns=(8, 13), norm_fn: Callable = normalize, hash_fn: Callable = hash_ngram) -> Set[int]:
    """Helper (tests / building a denylist from reference texts): all n-gram hashes of `texts`."""
    out: Set[int] = set()
    for t in texts:
        toks = norm_fn(t)
        for n in ns:
            for i in range(len(toks) - n + 1):
                out.add(hash_fn(toks[i : i + n]))
    return out
