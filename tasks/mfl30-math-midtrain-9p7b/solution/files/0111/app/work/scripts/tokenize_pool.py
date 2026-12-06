#!/usr/bin/env python3
"""Tokenize selected pool parts into flat uint32 token streams: per doc [BOS] + tokens + [EOS].
Writes /app/work/tok/<part_id>.bin (uint32) and <part_id>.idx (int64 doc start offsets, plus final end)
and <part_id>.json (stats). Optional transform for swallow_qa: drop '**Code Implementation N**:' sections.
Only pool text is used; no text is generated."""
import json, os, re, sys, time, argparse
import numpy as np
from multiprocessing import Pool

POOL = __import__("os").environ.get("POOL_DIR", "/app/data/pool")
OUT = "/app/work/tok"
TOK = "/models/delphi-9p7b/tokenizer.json"
BOS, EOS = 128000, 128001
_tok = None
SPECIAL_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")
CODE_RE = re.compile(r"\*\*Code Implementation\s*\d*\*\*:?.*?(?=\n\*\*Question\s*\d+\*\*|\Z)", re.S)


def init():
    global _tok
    from tokenizers import Tokenizer
    _tok = Tokenizer.from_file(TOK)


def strip_code(t):
    t2 = CODE_RE.sub("", t)
    t2 = re.sub(r"\n{3,}", "\n\n", t2).strip()
    return t2


def work(args):
    lines, transform = args
    texts = []
    n_drop_special = 0
    n_in_bytes = 0
    for l in lines:
        d = json.loads(l)
        t = d["text"]
        n_in_bytes += len(t.encode("utf-8"))
        if transform == "nocode":
            t = strip_code(t)
        if not t.strip():
            continue
        if "<|" in t and SPECIAL_RE.search(t):
            n_drop_special += 1
            continue
        texts.append(t)
    encs = _tok.encode_batch(texts, add_special_tokens=False)
    lens = np.fromiter((len(e.ids) + 2 for e in encs), dtype=np.int64, count=len(encs))
    arr = np.empty(int(lens.sum()), dtype=np.uint32)
    pos = 0
    for e in encs:
        n = len(e.ids)
        arr[pos] = BOS
        arr[pos + 1:pos + 1 + n] = e.ids
        arr[pos + 1 + n] = EOS
        pos += n + 2
    out_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return arr, lens, n_drop_special, n_in_bytes, out_bytes


def batches(path, transform, bs=1000):
    buf = []
    with open(path, "rb") as f:
        for l in f:
            buf.append(l)
            if len(buf) >= bs:
                yield (buf, transform)
                buf = []
    if buf:
        yield (buf, transform)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", help="part ids like swallow_qa or swallow_qa_00001[:nocode]")
    ap.add_argument("--workers", type=int, default=110)
    a = ap.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.makedirs(OUT, exist_ok=True)
    with Pool(a.workers, initializer=init) as pool:
        for spec in a.parts:
            pid, _, transform = spec.partition(":")
            name = pid + (f"__{transform}" if transform else "")
            if os.path.exists(os.path.join(OUT, name + ".json")):
                print("skip", name, flush=True)
                continue
            t0 = time.time()
            path = os.path.join(POOL, pid, "part-00000.jsonl")
            fbin = open(os.path.join(OUT, name + ".bin.tmp"), "wb")
            all_lens = []
            n_docs = n_tok = n_drop = in_b = out_b = 0
            for arr, lens, nd, ib, ob in pool.imap(work, batches(path, transform), chunksize=1):
                fbin.write(arr.tobytes())
                all_lens.append(lens)
                n_docs += len(lens); n_tok += int(arr.size); n_drop += nd; in_b += ib; out_b += ob
            fbin.close()
            lens = np.concatenate(all_lens) if all_lens else np.zeros(0, np.int64)
            idx = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            np.save(os.path.join(OUT, name + ".idx.npy"), idx)
            os.replace(os.path.join(OUT, name + ".bin.tmp"), os.path.join(OUT, name + ".bin"))
            st = {"part": pid, "transform": transform, "docs": n_docs, "tokens": n_tok, "dropped_special": n_drop,
                  "in_bytes": in_b, "out_bytes": out_b, "bytes_per_token": out_b / max(1, n_tok), "seconds": time.time() - t0}
            json.dump(st, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
            print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
