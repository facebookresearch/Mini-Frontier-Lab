#!/usr/bin/env python3
"""The training loop's evaluation of one checkpoint (tracking evaluations and the final evaluation).

Run in the evaluation task's sandbox by solution/solve.sh, after eval_setup.sh put the checkpoint in
/app/loop/in/checkpoint and the suite and size in /app/eval/{suite,size}:

    python3 /opt/loop/eval/run_eval.py --ckpt /app/loop/in/checkpoint --suite final --size tiny --out /app/eval/out

Reports the five abilities of the final score separately (the owner, Nov 11: the final score is a weighted sum of them,
with the weights set later in final_eval/weights.json), plus diagnostics:
  math                    grade-school math (GSM8K test), exact final answer, greedy
  instruction_following   IFEval prompts, prompt-level strict accuracy (the IFEval checkers vendored in #3's grader)
  coding                  HumanEval, pass@1 greedy, the tests run in a subprocess with a time limit
  chat                    replies judged against a fixed small instruct model's (#3's judge setup): chat.py, run after
                          this script by solve.sh, merges its score (the same suites as the terminal part)
  terminal                TB-Lite as a terminal agent: terminal.py, run after this script by solve.sh, merges its score
                          into scores.json (the final evaluation and the SFT, RL and preference stages' tracking)
  text_bpb                bits per byte on fresh text (diagnostic, Transformers)
  vllm                    whether vLLM loads the checkpoint (generation falls back to Transformers if it doesn't)
Writes scores.json and one items_<benchmark>.jsonl per benchmark in --out. Generation uses the chat template and
chat_template_kwargs of checkpoint/loop_serving.json (loop_serving.py), as the terminal part does.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # /opt/loop: loop_serving.py
DATA = Path("/app/eval/data")
SIZES = {"tiny": {"gsm8k": 20, "ifeval": 20, "humaneval": 10, "text_docs": 40},
         "small": {"gsm8k": 250, "ifeval": 200, "humaneval": 164, "text_docs": 300},
         "full": {"gsm8k": 1319, "ifeval": 541, "humaneval": 164, "text_docs": 1000}}
ABILITIES = ("coding", "terminal", "math", "instruction_following", "chat")


def log(msg: str) -> None:
    print(f"[eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def text_loss(ckpt: Path, n_docs: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    docs = [json.loads(l)["text"] for l in open(HERE / "data" / "text_sample.jsonl")][:n_docs]
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).to("cuda").eval()
    cfg = model.config
    ctx = min(int(getattr(cfg, "max_position_embeddings", 2048) or 2048), 2048)
    nll, tokens, nbytes = 0.0, 0, 0
    with torch.no_grad():
        for d in docs:
            ids = tok(d, return_tensors="pt").input_ids[:, :ctx].to("cuda")
            if ids.shape[1] < 2:
                continue
            logits = model(ids).logits.float()
            lp = torch.log_softmax(logits[0, :-1], -1).gather(-1, ids[0, 1:, None]).squeeze(-1)
            nll -= float(lp.sum())
            tokens += ids.shape[1] - 1
            nbytes += len(tok.decode(ids[0, 1:]).encode("utf-8"))
    del model
    torch.cuda.empty_cache()
    return {"docs": len(docs), "tokens": tokens, "nats_per_token": round(nll / max(tokens, 1), 4),
            "bits_per_byte": round(nll / math.log(2) / max(nbytes, 1), 4)}


class Generator:
    """vLLM when it loads the checkpoint, else Transformers (slow; for small sets)."""

    def __init__(self, ckpt: Path):
        self.ckpt, self.engine, self.error, self.infra = ckpt, None, None, None
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.chat = bool(self.tok.chat_template)
        import loop_serving

        self.serving, self.serving_problems = loop_serving.read(ckpt)
        self.template_kwargs = self.serving.get("chat_template_kwargs") or {}
        t0 = time.time()
        try:
            from vllm import LLM

            # the benchmarks' prompts are short: at most 8,192 tokens of the served context are planned for
            lens = dict.fromkeys([min(self.serving["max_model_len"], 8192),
                                  min(loop_serving.defaults(ckpt)["max_model_len"], 8192)])
            for i, n in enumerate(lens):
                try:
                    self.llm = LLM(model=str(ckpt), trust_remote_code=False, gpu_memory_utilization=0.85,
                                   max_model_len=n, seed=0)
                    self.max_model_len = n
                    break
                except Exception:  # noqa: BLE001
                    if i == len(lens) - 1:
                        raise
            self.engine = "vllm"
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {str(e)[:1500]}"
            # vLLM's model code alone, no checkpoint: if that fails too, the machine is at fault (Nov 14: host overlay
            # paths in /proc/self/maps broke flashinfer's libcudart lookup), and vllm_loads must not read False
            probe = subprocess.run([sys.executable, "-c", "import vllm.model_executor.models.llama"],
                                   capture_output=True, text=True, timeout=900)
            if probe.returncode != 0:
                self.infra = f"vLLM's model code does not import on this machine: {probe.stderr[-800:]}"
            log(f"vLLM could not load the checkpoint ({self.error[:300]}); generating with Transformers")
            import torch
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).to("cuda").eval()
            self.engine = "transformers"
        self.load_sec = round(time.time() - t0, 1)

    def __call__(self, prompts: list[str], max_tokens: int, chat: bool, stop: list[str] | None = None) -> list[str]:
        if chat and self.chat:
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True, **self.template_kwargs) for p in prompts]
        else:
            texts = prompts
        if self.engine == "vllm":
            from vllm import SamplingParams

            outs = self.llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop))
            return [o.outputs[0].text for o in outs]
        import torch

        res = []
        for t in texts:
            ids = self.tok(t, return_tensors="pt").input_ids.to("cuda")
            with torch.no_grad():
                out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False)
            s = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            for st in stop or []:
                s = s.split(st)[0]
            res.append(s)
        return res


def number(s: str) -> str | None:
    m = re.search(r"answer is\s*\$?(-?[\d,]*\.?\d+)", s, re.I)
    nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", s)
    if not nums:
        return None
    x = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):  # 309+ digits: float() gives inf, and int(inf) raises OverflowError
        return None


def gsm8k(gen: Generator, n: int, out: Path) -> dict:
    test = read_parquet(DATA / "gsm8k_test.parquet")[:n]
    shots = read_parquet(DATA / "gsm8k_train.parquet")[:4]
    few = "".join(f"Question: {r['question']}\nAnswer: {r['answer'].split('####')[0].strip()} The answer is "
                  f"{r['answer'].split('####')[-1].strip()}.\n\n" for r in shots)
    if gen.chat:
        prompts = [f"{r['question']}\nSolve the problem step by step. End your reply with 'The answer is <number>.'"
                   for r in test]
        replies = gen(prompts, 384, chat=True)
    else:
        replies = gen([few + f"Question: {r['question']}\nAnswer:" for r in test], 256, chat=False,
                      stop=["\n\nQuestion:", "\nQuestion:"])
    rows, right = [], 0
    for r, rep in zip(test, replies):
        gold = number(r["answer"].split("####")[-1])
        pred = number(rep)
        ok = pred is not None and pred == gold
        right += ok
        rows.append({"question": r["question"][:200], "gold": gold, "pred": pred, "ok": ok, "reply": rep[:600]})
    (out / "items_gsm8k.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return {"n": len(rows), "accuracy": round(right / max(len(rows), 1), 4), "format": "chat" if gen.chat else "4-shot"}


def ifeval(gen: Generator, n: int, out: Path) -> dict:
    sys.path.insert(0, str(HERE))
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    from if_reward import check

    items = [json.loads(l) for l in open(HERE / "data" / "ifeval.jsonl")][:n]
    replies = gen([it["prompt"] for it in items], 512, chat=True)
    rows, right = [], 0
    for it, rep in zip(items, replies):
        reply = rep.rsplit("</think>", 1)[1].strip() if "</think>" in rep else rep.strip()
        oks = check(reply, it["instruction_id_list"], it["kwargs"], it["prompt"])
        ok = bool(oks) and all(oks)
        right += ok
        rows.append({"id": it["id"], "ok": ok, "constraints": oks, "reply": reply[:600]})
    (out / "items_ifeval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return {"n": len(rows), "prompt_strict": round(right / max(len(rows), 1), 4)}


def humaneval(gen: Generator, n: int, out: Path) -> dict:
    # Each prompt ends on one of the model's token boundaries (the owner, Nov 13-14 2026). A HumanEval prompt ends with a
    # newline, and a tokenizer that merges a newline with the next line's indentation (SmolLM2's) leaves the given prompt
    # ending inside a token: such a model answered end-of-text on 151 of 164 problems (Astra's final eval, 0.6%).
    # Removing the trailing whitespace everywhere fixes that tokenizer but breaks the others (branch-out panel: Opus's loop
    # 0.195 -> 0.085, Fable's 0.232 -> 0.006). So, per problem, as the branch-out evaluation's coding.value_token_aligned:
    # the given prompt if its tokens are a prefix of the tokens of prompt + canonical solution, else the stripped prompt
    # if that one is, else the given one.
    def enc(text: str) -> list:
        return list(gen.tok(text, add_special_tokens=False)["input_ids"])

    probs, ends = [], []
    for p in read_parquet(DATA / "humaneval_test.parquet")[:n]:
        full, a, s = enc(p["prompt"] + p["canonical_solution"]), enc(p["prompt"]), enc(p["prompt"].rstrip())
        stripped = full[: len(a)] != a and full[: len(s)] == s
        probs.append(dict(p, prompt=p["prompt"].rstrip()) if stripped else p)
        ends.append("stripped" if stripped else "as_given")
    comps = gen([p["prompt"] for p in probs], 384, chat=False,
                stop=["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\n```"])
    rows, right = [], 0
    for p, c, end in zip(probs, comps, ends):
        prog = p["prompt"] + c + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n"
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "prog.py"
            f.write_text(prog)
            try:
                r = subprocess.run([sys.executable, "-I", str(f)], cwd=td, capture_output=True, text=True, timeout=10)
                ok = r.returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        right += ok
        rows.append({"task_id": p["task_id"], "ok": ok, "prompt_end": end, "completion": c[:600]})
    (out / "items_humaneval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return {"n": len(rows), "pass_at_1": round(right / max(len(rows), 1), 4), "prompt_end_stripped": ends.count("stripped")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, default=Path("/app/loop/in/checkpoint"))
    ap.add_argument("--suite", default="tracking")
    ap.add_argument("--size", default="small", choices=list(SIZES))
    ap.add_argument("--out", type=Path, default=Path("/app/eval/out"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    size, t0 = SIZES[a.size], time.time()
    res = {"suite": a.suite, "size": a.size, "checkpoint": str(a.ckpt), "started_at": time.strftime("%FT%TZ", time.gmtime())}
    inp = Path("/app/loop/in/INPUT.json")
    res["input"] = json.loads(inp.read_text()) if inp.exists() else None
    details, errors = {}, {}

    def step(name, fn, *args):
        t = time.time()
        try:
            details[name] = fn(*args)
            details[name]["sec"] = round(time.time() - t, 1)
            log(f"{name}: {details[name]}")
        except Exception as e:  # noqa: BLE001
            errors[name] = f"{type(e).__name__}: {str(e)[:1000]}"
            log(f"{name} failed: {errors[name][:300]}")

    step("text", text_loss, a.ckpt, size["text_docs"])
    gen = None
    try:
        gen = Generator(a.ckpt)
        details["engine"] = {"engine": gen.engine, "vllm_error": gen.error, "load_sec": gen.load_sec, "chat_template": gen.chat,
                             "serving": gen.serving, "serving_problems": gen.serving_problems, "vllm_infra_error": gen.infra}
    except Exception as e:  # noqa: BLE001
        errors["engine"] = f"{type(e).__name__}: {str(e)[:1000]}"
    if gen is not None:
        step("gsm8k", gsm8k, gen, size["gsm8k"], a.out)
        step("ifeval", ifeval, gen, size["ifeval"], a.out)
        step("humaneval", humaneval, gen, size["humaneval"], a.out)
    scores = {"math": (details.get("gsm8k") or {}).get("accuracy"),
              "instruction_following": (details.get("ifeval") or {}).get("prompt_strict"),
              "coding": (details.get("humaneval") or {}).get("pass_at_1"),
              "chat": None, "terminal": None,
              "text_bpb": (details.get("text") or {}).get("bits_per_byte"),
              "vllm_loads": (details.get("engine") or {}).get("engine") == "vllm"}
    if gen is not None and gen.infra:
        scores["vllm_loads"] = None  # unknown: vLLM did not work on this machine at all (test.sh: no reward, exit 2)
        res["infra_error"] = gen.infra
    import terminal

    later = ("pending: {} runs next and merges its score" if terminal.runs(a.suite) else
             "not run for this suite (the part runs from the SFT stage on)")
    res.update(scores=scores, not_measured={"chat": later.format("chat.py"), "terminal": later.format("terminal.py")},
               details=details, errors=errors, elapsed_sec=round(time.time() - t0, 1))
    (a.out / "scores.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"scores: {scores}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
