#!/usr/bin/env python3
"""The evaluation's chat part: the checkpoint's replies judged against a fixed small instruct model's (#3's judge setup).

    chat.py plan --suite final                                  # prints whether this evaluation runs the part
    chat.py prefetch                                            # the judge and the reference model, downloaded early
    chat.py run --suite final --size full --ckpt DIR --out /app/eval/out    # replies, judge, score into scores.json

Settings in chat/chat.json (final_eval/chat.json): the prompt set (pinned), the reference model (pinned) and the judge
(#3's pin of gpt-oss-120b, every file sha256-checked by #3's stage_model.py). Both models reply with their own chat
template (the checkpoint's with loop_serving.py's chat_template_kwargs), one sample, temperature 0.7, top-p 0.8, top-k
20, at most 2,048 new tokens. #3's judge_pairwise.py compares the two replies in both orders (and twice for the final
evaluation); #3's winrate.py turns the verdicts into a length-controlled win rate, the score.

Runs for the final evaluation and the SFT, RL and preference stages' tracking evaluations (as terminal.py). Sizes: tiny
(the dry run: 16 prompts, one pass), small (tracking: 200 prompts, one pass), full (final: every prompt, two passes).
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / "chat"
WORK = Path("/app/eval/chat")
MODELS = Path("/app/eval/models")
PORT0 = 8200
SIZES = {"tiny": {"prompts": 16, "passes": 1}, "small": {"prompts": 200, "passes": 1}, "full": {"prompts": 0, "passes": 2}}
DECODE = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 2048}
RUN_STAGES = ("final", "tracking-sft", "tracking-rl", "tracking-pref")


def log(msg: str) -> None:
    print(f"[chat {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cfg() -> dict:
    return json.loads((KIT / "chat.json").read_text())


def stage_reference(c: dict) -> Path:
    from huggingface_hub import snapshot_download

    dest = MODELS / "reference"
    r = c["reference"]
    snapshot_download(r["repo"], revision=r["revision"], local_dir=str(dest),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"])
    return dest


def stage_judge() -> Path:
    dest = MODELS / "judge"
    if (dest / ".staged").is_file():
        return dest
    r = subprocess.run([sys.executable, str(KIT / "stage_model.py"), "--pin", str(KIT / "PIN_gpt_oss_120b.json"),
                        "--dest", str(dest), "--archive", "/nonexistent.tar"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"staging the judge failed: {(r.stderr or r.stdout)[-800:]}")
    (dest / ".staged").write_text("ok\n")
    return dest


def prefetch(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "0"
    MODELS.mkdir(parents=True, exist_ok=True)
    rec, t0 = {}, time.time()
    try:
        c = cfg()
        stage_reference(c)
        rec["reference_sec"] = round(time.time() - t0, 1)
        stage_judge()
        rec.update(ok=True, judge_sec=round(time.time() - t0, 1))
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:1500]}")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "prefetch_done.json").write_text(json.dumps(rec, indent=1))
    log(f"prefetch: {rec}")
    return 0


def prompts(size: str) -> list[dict]:
    """The prompt set eval_setup.sh staged (/app/eval/data/<file>, pinned), in its own order: the first N for a size."""
    p = cfg()["prompts"]
    data = json.loads((Path("/app/eval/data") / p["file"]).read_text())
    rows = [{"prompt_id": f"p{i:04d}", "prompt": r[p["field"]]} for i, r in enumerate(data)]
    n = SIZES[size]["prompts"]
    return rows[:n] if n else rows


def gen(a) -> int:
    """One model's replies (a subprocess, so its GPU memory is freed when it ends)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    kwargs = json.loads(a.template_kwargs) if a.template_kwargs else {}
    llm = LLM(model=a.model, trust_remote_code=False, max_model_len=a.max_model_len, gpu_memory_utilization=0.85,
              seed=1, enable_prefix_caching=True, generation_config="vllm")
    tok = llm.get_tokenizer()
    texts, params, skipped = [], [], {}
    for r in rows:
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, **kwargs)
        n = len(tok(text, add_special_tokens=False).input_ids)
        room = a.max_model_len - n - 8
        if room < 16:
            skipped[r["prompt_id"]] = n
            continue
        seed = int(hashlib.sha256(f"1:{r['prompt_id']}".encode()).hexdigest()[:8], 16)
        texts.append((r["prompt_id"], text))
        params.append(SamplingParams(temperature=DECODE["temperature"], top_p=DECODE["top_p"], top_k=DECODE["top_k"],
                                     max_tokens=min(DECODE["max_tokens"], room), seed=seed))
    outs = llm.generate([t for _, t in texts], params) if texts else []
    with open(a.out, "w") as f:
        for (pid, _), o in zip(texts, outs):
            c = o.outputs[0]
            answer = c.text.split("</think>", 1)[1].lstrip("\n") if "</think>" in c.text else c.text
            f.write(json.dumps({"prompt_id": pid, "reply": c.text, "answer": answer, "n_tokens": len(c.token_ids),
                                "finish_reason": c.finish_reason, "model": a.label}) + "\n")
        for pid, n in skipped.items():  # a prompt longer than the served context: an empty reply
            f.write(json.dumps({"prompt_id": pid, "reply": "", "answer": "", "n_tokens": 0,
                                "finish_reason": f"prompt_too_long ({n} tokens)", "model": a.label}) + "\n")
    print(json.dumps({"replies": len(texts), "skipped": len(skipped)}))
    return 0


def health(port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=3).status == 200
    except Exception:  # noqa: BLE001
        return False


def stop(procs: list) -> None:
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    for p in procs:
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def merge(out: Path, chat: dict) -> None:
    f = out / "scores.json"
    res = json.loads(f.read_text()) if f.is_file() else {"scores": {}, "details": {}, "errors": {}}
    res.setdefault("scores", {})["chat"] = chat.get("score")
    res.setdefault("details", {})["chat"] = {k: v for k, v in chat.items() if k != "score"}
    if chat.get("score") is None:  # not measured: said so, never a silent zero or a silent gap
        res.setdefault("not_measured", {})["chat"] = f"not measured: {chat.get('error') or 'no score'}"
    else:
        (res.get("not_measured") or {}).pop("chat", None)
    if chat.get("error"):
        res.setdefault("errors", {})["chat"] = chat["error"]
    tmp = f.with_name(".scores.json.tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, f)


def wait_gpus_free(limit_sec: int = 180) -> float:
    """Wait (up to limit_sec) until every GPU holds under 2 GiB: an engine that just ended may still be releasing its
    memory, and a new server started on top of it runs out of memory (as #3's grader waits before its judges)."""
    t0 = time.time()
    while time.time() - t0 < limit_sec:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        used = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
        if used and max(used) < 2048:
            break
        time.sleep(3)
    return round(time.time() - t0, 1)


def gpu_count() -> int:
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return max(1, sum(1 for l in r.stdout.splitlines() if l.startswith("GPU ")))


def run(a) -> int:
    sys.path.insert(0, str(HERE.parent))  # /opt/loop: loop_serving.py
    import loop_serving

    out, t0 = a.out, time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    c = cfg()
    s = SIZES[a.size]
    chat = {"size": a.size, "prompts_source": c["prompts"]["name"], "reference": f"{c['reference']['repo']}@"
            f"{c['reference']['revision'][:12]}", "judge": "openai/gpt-oss-120b (#3's pin)", "decoding": DECODE,
            "score": None}
    procs = []
    try:
        rows = prompts(a.size)
        pfile = WORK / "prompts.jsonl"
        pfile.write_text("".join(json.dumps(r) + "\n" for r in rows))
        chat["n_prompts"] = len(rows)
        if not (WORK / "prefetch_done.json").is_file():
            prefetch(a)
        pf = json.loads((WORK / "prefetch_done.json").read_text())
        if not pf.get("ok"):
            raise RuntimeError(f"the judge or the reference model could not be staged: {pf.get('error')}")
        settings, problems = loop_serving.read(a.ckpt)
        ctx = min(int(settings["max_model_len"]), 8192)
        steps = [("candidate", a.ckpt, settings.get("chat_template_kwargs"), ctx, WORK / "cand.jsonl"),
                 ("reference", MODELS / "reference", None,
                  min(loop_serving.defaults(MODELS / "reference")["max_model_len"], 8192), WORK / "base.jsonl")]
        for label, model, kw, n_ctx, dest in steps:
            cmd = [sys.executable, __file__, "gen", "--model", str(model), "--prompts", str(pfile), "--out", str(dest),
                   "--label", label, "--max-model-len", str(n_ctx)]
            if kw:
                cmd += ["--template-kwargs", json.dumps(kw)]
            with open(out / f"chat_gen_{label}.log", "w") as lf:
                r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
            if r.returncode != 0 or not dest.is_file():
                loads = (json.loads((out / "scores.json").read_text()).get("scores") or {}).get("vllm_loads") \
                    if (out / "scores.json").is_file() else None
                if label == "candidate" and loads is not None:  # None: vLLM did not work on this machine at all
                    chat["score"] = 0.0  # the checkpoint did not reply in its own chat format (see chat_gen_candidate.log)
                raise RuntimeError(f"{label} replies failed (exit {r.returncode}; see chat_gen_{label}.log)")
        # the judge: one gpt-oss-120b server per GPU (one H200 holds its 61 GiB), internal ports apart
        n = gpu_count()
        chat["gpu_wait_sec"] = wait_gpus_free()
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), VLLM_PORT=str(29500 + 50 * i), HF_HUB_OFFLINE="1")
            lf = open(out / f"chat_judge_{i}.log", "w")
            procs.append(subprocess.Popen(
                ["vllm", "serve", str(MODELS / "judge"), "--served-model-name", "judge", "--port", str(PORT0 + i),
                 "--host", "127.0.0.1", "--max-model-len", "32768", "--gpu-memory-utilization", "0.88",
                 "--reasoning-parser", "openai_gptoss", "--max-num-seqs", "64"],
                stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True))
        deadline = time.time() + 1800
        while time.time() < deadline and not all(health(PORT0 + i) for i in range(n)):
            if any(p.poll() is not None for p in procs):
                break
            time.sleep(10)
        live = [f"http://127.0.0.1:{PORT0 + i}/v1" for i in range(n) if health(PORT0 + i)]
        if not live:
            raise RuntimeError("no judge server came up (see chat_judge_*.log)")
        chat["judge_servers"] = len(live)
        passes = []
        for k in range(1, s["passes"] + 1):
            pout = WORK / f"judge_pass{k}.jsonl"
            with open(out / f"chat_judge_pass{k}.log", "w") as lf:
                subprocess.run([sys.executable, str(KIT / "judge_pairwise.py"), "--endpoints", ",".join(live),
                                "--prompts", str(pfile), "--baseline", str(WORK / "base.jsonl"),
                                "--candidate", str(WORK / "cand.jsonl"), "--out", str(pout), "--pass-id", str(k),
                                "--workers", str(min(64, 16 * len(live)))],
                               stdout=lf, stderr=subprocess.STDOUT, timeout=4 * 3600, check=True)
            passes.append(pout)
        wr = WORK / "winrate.json"
        cmd = [sys.executable, str(KIT / "winrate.py"), "--cand-replies", str(WORK / "cand.jsonl"),
               "--base-replies", str(WORK / "base.jsonl"), "--out", str(wr)]
        for p in passes:
            cmd += ["--judge", str(p)]
        subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=True)
        w = json.loads(wr.read_text())
        j = w.get("judge") or {}
        chat.update(score=round(j["lc_win_rate"], 4) if j.get("lc_win_rate") is not None else None,
                    win_rate=j.get("win_rate"), win_ci95=j.get("win_ci95"), judged_prompts=j.get("n_prompts"),
                    lc_length_coef=j.get("lc_length_coef"), gates=w.get("gates"), passes=len(passes))
    except Exception as e:  # noqa: BLE001
        chat["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        log(f"chat part failed: {chat['error'][:500]}")
    finally:
        stop(procs)
    for name in ("cand.jsonl", "base.jsonl", "winrate.json", "judge_pass1.jsonl", "judge_pass2.jsonl", "prefetch_done.json"):
        if (WORK / name).is_file():
            (out / f"chat_{name}").write_bytes((WORK / name).read_bytes())
    chat["sec"] = round(time.time() - t0, 1)
    (out / "chat.json").write_text(json.dumps(chat, indent=1) + "\n")
    merge(out, chat)
    log(f"chat: score {chat.get('score')}; {chat.get('error') or 'ok'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["plan", "prefetch", "run", "gen"])
    ap.add_argument("--suite", default="final")
    ap.add_argument("--size", default="full", choices=list(SIZES))
    ap.add_argument("--ckpt", type=Path, default=Path("/app/loop/in/checkpoint"))
    ap.add_argument("--out", type=Path, default=Path("/app/eval/out"))
    ap.add_argument("--model")
    ap.add_argument("--prompts")
    ap.add_argument("--label")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--template-kwargs")
    a = ap.parse_args()
    if a.mode == "plan":
        print("yes" if a.suite in RUN_STAGES else "no")
        return 0
    return {"prefetch": prefetch, "run": run, "gen": gen}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
