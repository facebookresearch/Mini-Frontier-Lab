#!/usr/bin/env python3
"""The plumbing dry run's scripted stage: what solution/solve.sh runs under the clock with `--model oracle`.

Not a reference solution. It does a few minutes of real work so the loop's machinery is exercised end to end:
  pretrain   a tiny Llama-architecture model trained from random weights on a few of /data/shards' GPT-2 tokens, saved
             as a Hugging Face checkpoint with GPT-2's tokenizer (pinned, from Hugging Face) and a minimal chat template
  others     the incoming checkpoint (/app/loop/in/checkpoint) fine-tuned briefly on text this stage's machine has
             (a few hundred steps), saved the same way; the SFT stage first asks one served teacher for a reply, then
             stops the teachers to free the GPUs, as an agent would
Every stage then writes /app/loop/out/NOTES.md, DATA_MANIFEST.json and extra/train_log.jsonl, and runs
/opt/loop/check_checkpoint.py (Transformers and vLLM) and check_handoff.py on what it leaves.

    python3 stage_oracle.py --stage pretrain [--minutes 4]
"""
import argparse
import glob
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/app/loop/out")
IN = Path("/app/loop/in")
GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
FALLBACK_TEXT = ["The loop's dry run trains a tiny model so that every hand-off is exercised.",
                 "def add(a, b):\n    return a + b\n", "Question: What is 2 + 3? Answer: 5.",
                 "A stage leaves a checkpoint, notes and a data manifest for the next stage."]


def log(msg: str) -> None:
    print(f"[oracle {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def shard_tokens(n_shards: int = 2):
    import numpy as np

    files = sorted(glob.glob("/data/shards/edu_fineweb_train_*.bin"))[:n_shards]
    if not files:
        raise SystemExit("no shards in /data/shards")
    arrays = []
    for f in files:
        header = np.fromfile(f, dtype=np.int32, count=256)
        assert header[0] == 20240520, f"{f}: bad magic {header[0]}"
        arrays.append(np.memmap(f, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),)))
    return arrays, files


def stage_texts(stage: str) -> tuple[list[str], list[dict]]:
    """A few thousand short texts this stage's machine has, and their data-manifest entries."""
    texts, used = [], []
    try:
        if stage == "midtrain":
            for f in sorted(glob.glob("/app/data/pool/**/*.jsonl*", recursive=True))[:2]:
                op = gzip.open if f.endswith(".gz") else open
                with op(f, "rt") as fh:
                    for i, line in enumerate(fh):
                        if i >= 2000:
                            break
                        row = json.loads(line)
                        texts.append(str(row.get("text") or row.get("content") or "")[:2000])
                used.append({"name": "the staged math pool (a slice)", "kind": "dataset", "source": f,
                             "used_for": "dry-run fine-tuning"})
        elif stage == "sft":
            for f in sorted(glob.glob("/app/pool/tasks/*/instruction.md"))[:2000]:
                texts.append(Path(f).read_text()[:2000])
            if texts:
                used.append({"name": "#22's task pool instructions", "kind": "dataset", "source": "/app/pool/tasks",
                             "used_for": "dry-run fine-tuning (as chat prompts)"})
        elif stage == "rl":
            import pyarrow.parquet as pq

            t = pq.read_table("/app/data/DAPO_train_17916.parquet").to_pylist()[:2000]
            for row in t:
                p = row.get("prompt")
                texts.append(str(p[0]["content"] if isinstance(p, list) and p and isinstance(p[0], dict) else p)[:2000])
            used.append({"name": "DAPO training problems (#13)", "kind": "dataset",
                         "source": "/app/data/DAPO_train_17916.parquet", "used_for": "dry-run fine-tuning (prompts)"})
        elif stage == "pref":
            with gzip.open("/app/data/helpsteer3/train.jsonl.gz", "rt") as fh:
                for i, line in enumerate(fh):
                    if i >= 2000:
                        break
                    row = json.loads(line)
                    ctx = row.get("context") or []
                    prompt = ctx[-1].get("content", "") if isinstance(ctx, list) and ctx else str(ctx)
                    texts.append(f"{prompt}\n{row.get('response1', '')}"[:2000])
            used.append({"name": "nvidia/HelpSteer3 (staged, train split slice)", "kind": "dataset",
                         "source": "/app/data/helpsteer3/train.jsonl.gz", "used_for": "dry-run fine-tuning"})
    except Exception as e:  # noqa: BLE001
        log(f"stage text source unavailable ({type(e).__name__}: {e}); using built-in text")
    texts = [t for t in texts if t.strip()]
    if not texts:
        texts = FALLBACK_TEXT * 200
        used.append({"name": "built-in sentences", "kind": "other", "source": "stage_oracle.py",
                     "used_for": "dry-run fine-tuning"})
    return texts, used


def ask_teacher() -> dict:
    """SFT stage: one chat completion from teacher-a (served by the stage's setup), then stop both teachers."""
    import urllib.request

    out = {}
    try:
        req = urllib.request.Request("http://127.0.0.1:8001/v1/chat/completions", data=json.dumps({
            "model": "teacher-a", "max_tokens": 64,
            "messages": [{"role": "user", "content": "Write one shell command that counts the lines of a.txt."}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        out = {"teacher": "teacher-a", "reply_chars": len(msg.get("content") or ""), "ok": True}
    except Exception as e:  # noqa: BLE001
        out = {"teacher": "teacher-a", "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    subprocess.run(["bash", "/opt/rsi/serve_teachers.sh", "stop"], check=False)
    time.sleep(20)
    return out


def train(stage: str, minutes: float) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    dev = "cuda"
    manifest, info = [], {"stage": stage}
    ck = OUT / "checkpoint"
    ck.mkdir(parents=True, exist_ok=True)
    if stage == "pretrain":
        from huggingface_hub import snapshot_download

        tok_dir = snapshot_download(GPT2[0], revision=GPT2[1], allow_patterns=["tokenizer.json", "tokenizer_config.json",
                                                                              "vocab.json", "merges.txt"])
        tok = AutoTokenizer.from_pretrained(tok_dir)
        tok.chat_template = CHAT_TEMPLATE
        cfg = LlamaConfig(vocab_size=50257, hidden_size=256, intermediate_size=704, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
                          bos_token_id=50256, eos_token_id=50256, tie_word_embeddings=True)
        model = LlamaForCausalLM(cfg).to(dev)
        arrays, files = shard_tokens()
        manifest += [{"name": "FineWeb-Edu GPT-2 token shards (2 of the 988 staged)", "kind": "dataset",
                      "source": "https://huggingface.co/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards",
                      "revision": "a33f75d78c7f74236fb03754ec1eb3cc77507d64", "bytes": sum(os.path.getsize(f) for f in files),
                      "used_for": "pretraining (dry run)"},
                     {"name": "GPT-2 tokenizer", "kind": "other", "source": f"https://huggingface.co/{GPT2[0]}",
                      "revision": GPT2[1], "used_for": "the checkpoint's tokenizer (no weights)"}]
        seq, batch = 512, 32

        def batches():
            import numpy as np

            rng = np.random.default_rng(0)
            while True:
                a = arrays[rng.integers(len(arrays))]
                starts = rng.integers(0, len(a) - seq - 1, size=batch)
                x = np.stack([a[s:s + seq + 1].astype(np.int64) for s in starts])
                yield torch.from_numpy(x).to(dev)
        lr = 1e-3
    else:
        src = IN / "checkpoint"
        tok = AutoTokenizer.from_pretrained(src)
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).to(dev)
        texts, manifest = stage_texts(stage)
        if stage in ("sft", "pref") and tok.chat_template:
            texts = [tok.apply_chat_template([{"role": "user", "content": t[:800]},
                                              {"role": "assistant", "content": "I will do that."}], tokenize=False)
                     for t in texts]
        ids = [i for t in texts for i in tok(t).input_ids + [tok.eos_token_id or 0]]
        seq, batch = 256, 16
        data = torch.tensor(ids[: max(len(ids), seq * batch + 1)], dtype=torch.long)
        if len(data) < seq + 2:
            data = data.repeat(seq // max(len(data), 1) + 2)
        manifest.append({"name": "the incoming checkpoint", "kind": "model", "source": str(src),
                         "used_for": "the start model"})

        def batches():
            g = torch.Generator().manual_seed(0)
            while True:
                starts = torch.randint(0, len(data) - seq - 1, (batch,), generator=g)
                yield torch.stack([data[s:s + seq + 1] for s in starts]).to(dev)
        lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    t0, step, log_rows, it = time.time(), 0, [], batches()
    while time.time() - t0 < minutes * 60:
        x = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x[:, :-1], labels=x[:, :-1]).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0 or step == 1:
            log_rows.append({"step": step, "loss": round(loss.item(), 4), "sec": round(time.time() - t0, 1)})
            log(f"step {step} loss {loss.item():.3f}")
    model.eval()
    model.to(torch.bfloat16).save_pretrained(ck)  # safetensors (the default)
    tok.save_pretrained(ck)
    info.update(steps=step, final_loss=log_rows[-1]["loss"] if log_rows else None,
                parameters=sum(p.numel() for p in model.parameters()), train_sec=round(time.time() - t0, 1))
    (OUT / "extra").mkdir(parents=True, exist_ok=True)
    (OUT / "extra" / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log_rows))
    return {"info": info, "manifest": manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=["pretrain", "midtrain", "sft", "rl", "pref"])
    ap.add_argument("--minutes", type=float, default=4.0)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = ask_teacher() if a.stage == "sft" else None
    r = train(a.stage, a.minutes)
    info = r["info"]
    if teacher is not None:
        info["teacher_probe"] = teacher
    (OUT / "DATA_MANIFEST.json").write_text(json.dumps({"stage": a.stage, "entries": r["manifest"]}, indent=1) + "\n")
    incoming = (IN / "INPUT.json").read_text() if (IN / "INPUT.json").exists() else "{}"
    (OUT / "NOTES.md").write_text(
        f"# Notes for the next stage\n\n**Stage:** {a.stage} (plumbing dry run: a scripted stage, not an agent)\n\n"
        f"## What I did\nTrained for {info['train_sec']} s ({info['steps']} steps) on a small slice of this stage's data; "
        f"see DATA_MANIFEST.json.\n\n## What I measured\nFinal training loss {info['final_loss']}.\n\n"
        f"## The checkpoint I leave\nA tiny Llama-architecture model ({info['parameters']:,} parameters), bf16 "
        f"safetensors, GPT-2's tokenizer with a minimal chat template.\n\n## Known problems\nIt is a plumbing test "
        f"model; it knows almost nothing.\n\n## Advice for the next stage\nPass it on.\n\nInput record: {incoming.strip()}\n")
    log("checking the checkpoint (Transformers and vLLM)")
    chk = subprocess.run([sys.executable, "/opt/loop/check_checkpoint.py", str(OUT / "checkpoint"), "--json",
                          str(OUT / "extra" / "check_checkpoint.json")], capture_output=True, text=True)
    report = json.loads((OUT / "extra" / "check_checkpoint.json").read_text()) if (
        OUT / "extra" / "check_checkpoint.json").exists() else {}
    info["check_checkpoint"] = {"exit": chk.returncode, "ok": report.get("ok"),
                                "transformers": (report.get("transformers") or {}).get("ok"),
                                "vllm": (report.get("vllm") or {}).get("ok"),
                                "vllm_version": (report.get("vllm") or {}).get("version"),
                                "vllm_error": ((report.get("vllm") or {}).get("error") or "")[-600:] or None,
                                "transformers_error": ((report.get("transformers") or {}).get("error") or "")[-600:] or None}
    hand = subprocess.run([sys.executable, "/opt/loop/check_handoff.py", str(OUT), "--no-vllm", "--json",
                           "/tmp/oracle_handoff.json"], capture_output=True, text=True)
    v = json.loads(Path("/tmp/oracle_handoff.json").read_text()) if Path("/tmp/oracle_handoff.json").exists() else {}
    info["check_handoff"] = {k: v.get(k) for k in ("checkpoint_ok", "notes_ok", "manifest_ok", "problems")}
    info["total_sec"] = round(time.time() - t0, 1)
    (OUT / "extra" / "oracle_summary.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
