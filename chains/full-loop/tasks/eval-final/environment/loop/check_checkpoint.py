#!/usr/bin/env python3
"""Check that a checkpoint loads in Hugging Face Transformers and in vLLM from its own files, with no custom code.

    python3 /opt/loop/check_checkpoint.py /app/loop/out/checkpoint            # Transformers, then vLLM on one GPU
    python3 /opt/loop/check_checkpoint.py DIR --no-vllm                       # Transformers only (on CPU without GPUs)
    python3 /opt/loop/check_checkpoint.py DIR --json report.json

What it checks:
  - files: config.json with an architecture and no custom-code entry (auto_map), weights in *.safetensors, tokenizer files;
  - Transformers: AutoConfig, AutoTokenizer and AutoModelForCausalLM load it with trust_remote_code=False, and a forward
    pass gives finite next-token logits;
  - vLLM (in its own process): LLM(model=DIR) loads it with trust_remote_code=False and generates a few tokens.
    The Python that has vLLM: $LOOP_VLLM_PYTHON, else /opt/loop/vllm/bin/python if that exists, else this Python.
Prints one JSON report; exit 0 when every check that ran passed.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROMPTS = ["The capital of France is", "def fibonacci(n):"]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")


def check_files(d: Path) -> dict:
    out = {"ok": False, "problems": []}
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        out["problems"].append("no config.json")
        return out
    try:
        cfg = json.loads(cfg_path.read_text())
    except ValueError as e:
        out["problems"].append(f"config.json does not parse: {e}")
        return out
    out["architectures"] = cfg.get("architectures")
    out["model_type"] = cfg.get("model_type")
    if not cfg.get("architectures"):
        out["problems"].append("config.json names no architecture")
    if cfg.get("auto_map"):
        out["problems"].append("config.json has auto_map (custom model code), which the loop does not allow")
    weights = sorted(p.name for p in d.glob("*.safetensors"))
    out["safetensors_files"] = len(weights)
    out["weights_bytes"] = sum((d / w).stat().st_size for w in weights)
    if not weights:
        out["problems"].append("no *.safetensors weights")
    if len(weights) > 1 and not (d / "model.safetensors.index.json").is_file():
        out["problems"].append("several safetensors files but no model.safetensors.index.json")
    out["tokenizer_files"] = [f for f in TOKENIZER_FILES if (d / f).is_file()]
    if not any(f in out["tokenizer_files"] for f in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        out["problems"].append("no tokenizer files (tokenizer.json, tokenizer.model or vocab.json)")
    tc = d / "tokenizer_config.json"
    if tc.is_file():
        try:
            out["chat_template"] = bool(json.loads(tc.read_text()).get("chat_template")) or (d / "chat_template.jinja").is_file()
        except ValueError:
            out["problems"].append("tokenizer_config.json does not parse")
    out["ok"] = not out["problems"]
    return out


def check_transformers(d: Path) -> dict:
    out = {"ok": False}
    t0 = time.time()
    try:
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        out["versions"] = {"transformers": transformers.__version__, "torch": torch.__version__}
        AutoConfig.from_pretrained(d, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(d, trust_remote_code=False)
        cuda = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=False,
                                                     dtype=torch.bfloat16 if cuda else torch.float32)
        model.to("cuda" if cuda else "cpu").eval()
        out["parameters"] = sum(p.numel() for p in model.parameters())
        out["device"] = "cuda" if cuda else "cpu"
        ids = tok(PROMPTS[0], return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            logits = model(ids).logits.float()
        out["logits_finite"] = bool(torch.isfinite(logits).all())
        out["vocab_logits"] = int(logits.shape[-1])
        out["next_token"] = tok.decode([int(logits[0, -1].argmax())])
        out["ok"] = out["logits_finite"]
        del model
        if cuda:
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001  (reported)
        out["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    out["sec"] = round(time.time() - t0, 1)
    return out


VLLM_CHILD = r"""
import json, sys

def main():
    path, prompts = sys.argv[1], json.loads(sys.argv[2])
    from vllm import LLM, SamplingParams
    import vllm
    cfg = json.load(open(path + "/config.json"))
    ctx = cfg.get("max_position_embeddings") or cfg.get("n_positions") or 2048
    llm = LLM(model=path, trust_remote_code=False, gpu_memory_utilization=0.4, max_model_len=min(int(ctx), 2048),
              enforce_eager=True, seed=0)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=8))
    print("VLLM_RESULT " + json.dumps({"version": vllm.__version__, "completions": [o.outputs[0].text for o in outs],
                                       "tokens": [len(o.outputs[0].token_ids) for o in outs]}))

if __name__ == "__main__":
    main()
"""


def vllm_python() -> str:
    if os.environ.get("LOOP_VLLM_PYTHON"):
        return os.environ["LOOP_VLLM_PYTHON"]
    if Path("/opt/loop/vllm/bin/python").exists():
        return "/opt/loop/vllm/bin/python"
    return sys.executable


def check_vllm(d: Path, timeout: int) -> dict:
    out = {"ok": False, "python": vllm_python()}
    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(VLLM_CHILD)
        child = f.name
    try:
        env = {**os.environ, "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        r = subprocess.run([out["python"], child, str(d), json.dumps(PROMPTS)], capture_output=True, text=True,
                           timeout=timeout, env=env)
        line = next((l for l in r.stdout.splitlines() if l.startswith("VLLM_RESULT ")), None)
        if r.returncode == 0 and line:
            out.update(json.loads(line[len("VLLM_RESULT "):]))
            out["ok"] = all(n > 0 for n in out["tokens"])
        else:
            out["error"] = f"exit {r.returncode}: {(r.stderr or r.stdout)[-2000:]}"
    except subprocess.TimeoutExpired:
        out["error"] = f"vLLM did not finish within {timeout} s"
    finally:
        os.unlink(child)
    out["sec"] = round(time.time() - t0, 1)
    return out


def check(d: Path, vllm: bool = True, vllm_timeout: int = 900) -> dict:
    report = {"checkpoint": str(d), "files": check_files(d)}
    if report["files"]["ok"]:
        report["transformers"] = check_transformers(d)
        if vllm:
            report["vllm"] = check_vllm(d, vllm_timeout)
    parts = [report["files"]] + [report[k] for k in ("transformers", "vllm") if k in report]
    report["ok"] = all(p["ok"] for p in parts) and "transformers" in report
    report["checked"] = ["files"] + [k for k in ("transformers", "vllm") if k in report]
    if report["files"].get("weights_bytes"):
        report["checkpoint_gb"] = round(report["files"]["weights_bytes"] / 1e9, 3)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--no-vllm", action="store_true", help="skip the vLLM check (for machines without a GPU)")
    ap.add_argument("--vllm-timeout", type=int, default=900)
    ap.add_argument("--json", type=Path, help="also write the report here")
    a = ap.parse_args()
    report = check(a.checkpoint.resolve(), vllm=not a.no_vllm, vllm_timeout=a.vllm_timeout)
    text = json.dumps(report, indent=1, default=str)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
