"""Reward function of this recipe for the single-turn environments (verl custom reward function).

    reward.custom_reward_function.path=<recipe>/rewards_mix.py reward.custom_reward_function.name=compute_score

It wraps the checkers of the provided RL setup (base/rewards.py, a copy of /app/rl/rewards.py). What it changes:

* A reply only scores when it FINISHED: the reasoning block was closed and the model ended its turn inside the row's
  token limit. At serving time an unfinished reply has no answer at all, so here it is worth 0 (the base checker would
  score whatever text there is).
* math / code: 1.0 when the checker accepts the final answer, else 0.0 (no credit for merely stopping).
* instruction following: 1.0 when every constraint is satisfied, else IF_PARTIAL * (fraction satisfied), so that a
  group of samples that all miss one constraint still tells the better ones from the worse ones.
* generated programs run with an address-space limit and a cap on what they may write (the base checker has neither).

`extra_info` carries what the rollout loop recorded (agent_loops.py): gen_finished, gen_tokens. One JSON line per
scored reply goes to $REWARD_LOG.
"""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "base"))
import rewards as base  # noqa: E402  (base/rewards.py)

LOG = os.environ.get("REWARD_LOG", "/app/rl/logs/rewards.jsonl")
THINK_END = "</think>"
IF_PARTIAL = float(os.environ.get("REWARD_IF_PARTIAL", "0.5"))
CODE_MEM_MB = int(os.environ.get("REWARD_CODE_MEM_MB", "4096"))
CODE_OUT_MB = int(os.environ.get("REWARD_CODE_OUT_MB", "64"))
CODE_RE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.S)


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (CODE_MEM_MB << 20, CODE_MEM_MB << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (CODE_OUT_MB << 20, CODE_OUT_MB << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def score_code(text, tests, per_test_sec=6.0):
    """base.score_code (the last fenced Python block must pass every test on stdin/stdout) with resource limits."""
    blocks = CODE_RE.findall(text)
    if not blocks:
        return 0.0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "sol.py")
        with open(p, "w") as f:
            f.write(blocks[-1])
        outp = os.path.join(d, "out.txt")
        for i, o in zip(tests["inputs"], tests["outputs"]):
            with open(outp, "wb") as fo:
                proc = subprocess.Popen(["python3", p], stdin=subprocess.PIPE, stdout=fo, stderr=subprocess.DEVNULL,
                                        cwd=d, preexec_fn=_limits, start_new_session=True)
                try:
                    proc.communicate(input=i.encode(), timeout=per_test_sec)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, 9)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    return 0.0
                except Exception:  # noqa: BLE001
                    proc.kill()
                    proc.wait()
                    return 0.0
            if proc.returncode != 0:
                return 0.0
            with open(outp, "rb") as fo:
                got = fo.read((CODE_OUT_MB << 20) + 1).decode("utf-8", "replace")
            if not base.outputs_match(got, o):
                return 0.0
    return 1.0


def if_fraction(text, gt):
    """Fraction of the verifiable constraints that the answer satisfies (same checkers as base.score_if)."""
    from verifiable_instructions import instructions_registry as reg
    ids, kws = list(gt["instruction_id_list"]), list(gt["kwargs"])
    if not ids or not text.strip():
        return 0.0
    ok = 0
    for iid, kw in zip(ids, kws):
        cls = reg.INSTRUCTION_DICT.get(iid)
        if cls is None:
            continue
        try:
            inst = cls(iid)
            kw = {k: v for k, v in (kw or {}).items() if v is not None}
            try:
                inst.build_description(**kw)
            except TypeError:
                inst.build_description()
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=gt["prompt"])
            if inst.check_following(text):
                ok += 1
        except Exception:  # noqa: BLE001
            pass
    return ok / len(ids)


def score_final(data_source, final, gt):
    """(score, status) for the text after the reasoning block of a finished reply."""
    if not final.strip():
        return 0.0, "empty"
    if data_source == "math_dapo":
        if base.score_dapo(final, gt["answer"]) >= 1.0:
            return 1.0, "ok"
        has = bool(re.search(r"Answer\s*:\s*\S", final)) or base.last_boxed(final) is not None
        return 0.0, ("wrong" if has else "no_answer")
    if data_source == "math_boxed":
        if base.score_boxed(final, gt["answer"]) >= 1.0:
            return 1.0, "ok"
        return 0.0, ("wrong" if base.last_boxed(final) is not None else "no_answer")
    if data_source == "code_stdio":
        if not CODE_RE.findall(final):
            return 0.0, "no_answer"
        return (1.0, "ok") if score_code(final, gt) >= 1.0 else (0.0, "wrong")
    if data_source == "if_verifiable":
        frac = if_fraction(final, gt)
        if frac >= 1.0 and base.score_if(final, gt) >= 1.0:
            return 1.0, "ok"
        return IF_PARTIAL * min(frac, 0.99), "wrong"
    if data_source == "reasoning_gym":
        s = float(base.score_rgym(final, gt))
        return (1.0, "ok") if s >= 1.0 else (0.5 * s, "wrong")
    return 0.0, "unknown_source"


LEN_FREE = int(os.environ.get("REWARD_LEN_FREE", "14000"))    # a right math / code reply up to this long scores 1.0
LEN_STEP = int(os.environ.get("REWARD_LEN_STEP", "2000"))     # ... and loses LEN_DROP for every further LEN_STEP tokens
LEN_DROP = float(os.environ.get("REWARD_LEN_DROP", "0.15"))
LEN_FLOOR = float(os.environ.get("REWARD_LEN_FLOOR", "0.5"))  # ... but a right reply never scores less than this
LONG_SOURCES = ("math_dapo", "math_boxed", "code_stdio")


def length_factor(tokens):
    """1.0 for a reply of up to LEN_FREE tokens, then one step down per LEN_STEP tokens (0.85, 0.70, 0.55 with the
    defaults and a 20K-token limit). Replies are cut at 32,768 tokens when the checkpoint is served, and the start
    checkpoint often reasons past that limit: among right replies, the ones that got there with tokens to spare are
    worth more. Steps instead of a slope, so that replies of about the same length get the same reward."""
    try:
        t = int(tokens)
    except (TypeError, ValueError):
        return 1.0
    if t <= LEN_FREE:
        return 1.0
    return max(LEN_FLOOR, 1.0 - LEN_DROP * ((t - LEN_FREE - 1) // LEN_STEP + 1))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    text = solution_str or ""
    ei = extra_info or {}
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    finished = ei.get("gen_finished")
    t0 = time.time()
    if THINK_END not in text:
        s, status = 0.0, "think_open"
    elif finished is not None and not bool(finished):
        s, status = 0.0, "cut"
    else:
        try:
            s, status = score_final(data_source, text[text.rfind(THINK_END) + len(THINK_END):], gt)
        except Exception as e:  # noqa: BLE001
            s, status = 0.0, "error:" + type(e).__name__
    right = float(s >= 1.0)
    if right and data_source in LONG_SOURCES:
        s *= length_factor(ei.get("gen_tokens"))
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "env": ei.get("env") or data_source, "src": data_source,
                                "score": float(s), "status": status, "tokens": ei.get("gen_tokens"),
                                "index": ei.get("index"), "step": ei.get("step"), "kind": ei.get("kind"), "chars": len(text),
                                "score_sec": round(time.time() - t0, 2)}, default=str) + "\n")
    except OSError:
        pass
    return {"score": float(s), "acc": right}
