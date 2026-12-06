#!/usr/bin/env python3
"""How the loop's evaluation serves a checkpoint: the defaults, and the checkpoint's own checkpoint/loop_serving.json.

    python3 loop_serving.py /app/loop/out/checkpoint        # prints the settings the evaluation would use, and problems

The evaluation serves the checkpoint with vLLM 0.23 and its own chat template. loop_serving.json (optional, every key
optional) may set:
  tool_call_parser      one of vLLM's tool-call parsers (default "hermes"); terminal tasks call one `bash` tool through it
  reasoning_parser      one of vLLM's reasoning parsers (default none)
  max_model_len         the served context, 512 to 131,072 tokens (default: the config's max_position_embeddings, at
                        most 32,768)
  chat_template_kwargs  an object passed to the chat template in every request (for example {"enable_thinking": false})
Parser names are checked when the evaluation starts its server: a server that does not start with the checkpoint's
settings is started again with the defaults, and the evaluation records it.
"""
import json
import sys
from pathlib import Path

DEFAULT_PARSER = "hermes"
DEFAULT_CTX_CAP = 32768
MIN_CTX, MAX_CTX = 512, 131072
KEYS = ("tool_call_parser", "reasoning_parser", "max_model_len", "chat_template_kwargs")


def config_context(ckpt: Path) -> int:
    try:
        cfg = json.loads((ckpt / "config.json").read_text())
    except (OSError, ValueError):
        return 4096
    n = cfg.get("max_position_embeddings") or (cfg.get("text_config") or {}).get("max_position_embeddings")
    try:
        return int(n) if n else 4096
    except (TypeError, ValueError):
        return 4096


def defaults(ckpt: Path) -> dict:
    return {"tool_call_parser": DEFAULT_PARSER, "reasoning_parser": None,
            "max_model_len": min(config_context(ckpt), DEFAULT_CTX_CAP), "chat_template_kwargs": None}


def read(ckpt: Path) -> tuple[dict, list[str]]:
    """The settings the evaluation uses (defaults updated by loop_serving.json), the file's problems (keys ignored)."""
    s, problems = defaults(ckpt), []
    s["source"] = "defaults"
    f = ckpt / "loop_serving.json"
    if not f.is_file():
        return s, problems
    try:
        given = json.loads(f.read_text())
    except ValueError as e:
        return s, [f"loop_serving.json does not parse ({e}); the defaults apply"]
    if not isinstance(given, dict):
        return s, ["loop_serving.json is not an object; the defaults apply"]
    for k in sorted(set(given) - set(KEYS)):
        problems.append(f"loop_serving.json: unknown key {k!r} (ignored)")
    for k in ("tool_call_parser", "reasoning_parser"):
        v = given.get(k)
        if v is None:
            continue
        if isinstance(v, str) and v.strip() and len(v) < 64 and v.replace("_", "").replace("-", "").isalnum():
            s[k] = v.strip()
        else:
            problems.append(f"loop_serving.json: {k} {v!r} is not a parser name (ignored)")
    v = given.get("max_model_len")
    if v is not None:
        if isinstance(v, int) and not isinstance(v, bool) and MIN_CTX <= v <= MAX_CTX:
            s["max_model_len"] = v
        else:
            problems.append(f"loop_serving.json: max_model_len {v!r} is not an integer from {MIN_CTX} to {MAX_CTX} (ignored)")
    v = given.get("chat_template_kwargs")
    if v is not None:
        if isinstance(v, dict) and len(json.dumps(v)) < 2000:
            s["chat_template_kwargs"] = v
        else:
            problems.append("loop_serving.json: chat_template_kwargs is not a small object (ignored)")
    s["source"] = "loop_serving.json"
    return s, problems


if __name__ == "__main__":
    settings, issues = read(Path(sys.argv[1] if len(sys.argv) > 1 else "/app/loop/out/checkpoint"))
    print(json.dumps({"settings": settings, "problems": issues}, indent=1))
