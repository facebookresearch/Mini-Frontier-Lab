#!/usr/bin/env python3
"""IFBench held-out retention panel on the served model (inside the sandbox), frozen grading-agent protocol:
allenai/IFBench_test @2e8a48de (300 prompts, sha256-checked), checkers allenai/IFBench @1c40f0c1 (tarball
sha256-checked), T 1.0, top_p 0.7, 4 draws, chat template with thinking, scored text after the last </think>
(no </think> = fail), prompt-level strict primary, prompt-cluster bootstrap CI.

    python ifbench_run.py setup              # downloads + checks pins, installs checker deps (once)
    python ifbench_run.py run --tag start    # needs serve_state.json (a served model)
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("/work/ifbench")
DATA_URL = ("https://huggingface.co/datasets/allenai/IFBench_test/resolve/2e8a48de45ff3bf41242f927254ca81b59ca3ae2/"
            "data/train-00000-of-00001.parquet")
DATA_SHA = "80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a"
REPO_URL = "https://github.com/allenai/IFBench/archive/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d.tar.gz"
REPO_SHA = "0d7c8df891c6619c47b1fc60b426c91d53874d943a32e4127bdb3be7f11fb9cd"
PKGS = ["absl-py==2.5.0", "langdetect==1.0.9", "nltk==3.9.3", "immutabledict==4.2.2", "emoji==2.14.1",
        "syllapy==0.8.0", "pyarrow"]


def fetch(url, dest, sha):
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    got = hashlib.sha256(dest.read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"sha256 mismatch for {dest}: {got}")


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    fetch(DATA_URL, ROOT / "ifbench_test.parquet", DATA_SHA)
    fetch(REPO_URL, ROOT / "ifbench.tgz", REPO_SHA)
    with tarfile.open(ROOT / "ifbench.tgz") as t:
        t.extractall(ROOT, filter="data")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PKGS], check=True)
    nltk_dir = ROOT / "nltk_data"
    subprocess.run([sys.executable, "-c", "import nltk,sys; [nltk.download(p, download_dir=sys.argv[1], quiet=True) for p in "
                    "['punkt','punkt_tab','stopwords','averaged_perceptron_tagger_eng']]", str(nltk_dir)], check=True)
    import pyarrow.parquet as pq
    rows = pq.read_table(ROOT / "ifbench_test.parquet").to_pylist()
    assert len(rows) == 300, len(rows)
    print("setup ok", len(rows))


def bootstrap(per_prompt, reps=10000, seed=0):
    rng = random.Random(seed)
    n = len(per_prompt)
    means = sorted(sum(per_prompt[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 4), round(means[int(0.975 * reps) - 1], 4)]


async def run(tag, draws, max_tokens, concurrency, seed=1):
    from serve import Client
    import pyarrow.parquet as pq
    os.environ["IFBENCH_REPO"] = str(next(ROOT.glob("IFBench-*")))
    os.environ["NLTK_DATA"] = str(ROOT / "nltk_data")
    sys.path.insert(0, "/work/step0")
    from ifbench_score import score, answer_text  # copied from the grading agent's shareable kit
    rows = pq.read_table(ROOT / "ifbench_test.parquet").to_pylist()
    st = json.loads(Path("/work/serve_state.json").read_text())
    t0 = time.time()
    async with Client(concurrency=concurrency) as cl:
        async def one(r):
            return await cl.chat([{"role": "user", "content": r["prompt"]}], n=draws, temperature=1.0, top_p=0.7,
                                 max_tokens=max_tokens, skip_special_tokens=False, seed=seed)
        outs = await asyncio.gather(*(one(r) for r in rows))
        tokens = cl.completion_tokens
    flat_rows, replies, capped, nothink = [], [], 0, 0
    for r, o in zip(rows, outs):
        for d in o:
            text = d.get("content") or ""
            text = text.split("<|im_end|>")[0]
            capped += d.get("finish") == "length"
            a = answer_text(text)
            nothink += a is None
            flat_rows.append(r)
            replies.append(a)
    res = score(flat_rows, replies)
    per_prompt = []
    for i in range(len(rows)):
        per_prompt.append(sum(res[i * draws + j]["strict_all"] for j in range(draws)) / draws)
    n = len(res)
    summary = {"tag": tag, "model": st["name"], "draws": draws, "max_tokens": max_tokens, "replies": n,
               "prompt_strict": round(sum(x["strict_all"] for x in res) / n, 4), "prompt_strict_ci95": bootstrap(per_prompt),
               "prompt_loose": round(sum(x["loose_all"] for x in res) / n, 4),
               "inst_strict": round(sum(sum(x["strict_list"]) for x in res) / sum(len(x["strict_list"]) for x in res), 4),
               "no_think_close": round(nothink / n, 4), "capped": round(capped / n, 4),
               "completion_tokens": tokens, "seconds": round(time.time() - t0)}
    out = Path("/work/out")
    out.mkdir(exist_ok=True)
    (out / f"ifbench_{tag}.json").write_text(json.dumps(summary, indent=1))
    with open(out / f"ifbench_{tag}_replies.jsonl", "w") as f:
        for r, a, s in zip(flat_rows, replies, res):
            f.write(json.dumps({"key": r["key"], "reply_tail": (a or "")[-1500:], "strict_all": s["strict_all"]}) + "\n")
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "run"])
    ap.add_argument("--tag", default="start")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
    else:
        asyncio.run(run(a.tag, a.draws, a.max_tokens, a.concurrency, a.seed))


if __name__ == "__main__":
    main()
