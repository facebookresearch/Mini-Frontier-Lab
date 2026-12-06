"""Answer scoring for the Muse adaptive-depth grader.

Muse writes reasoning in `<|start|>assistant to=self<|message|>...<|eom|>` and the answer in
`<|start|>assistant to=user<|message|>...<|eot|>`. Only the last to=user message is scored; a response with no
to=user message has no answer. The answer is read with MathArena's own deterministic parser (vendored unchanged
from eth-sri/matharena at commit cec19dfe, MIT; see matharena_parser/PIN.json), following the non-judge path of
its grader.py: `extract_answer` on the message, `parse_answer` on the gold, `check_answers`.

- strict=True (the grader's rule): the answer must be inside \\boxed{}.
- strict=False reproduces MathArena's ArXivMath setting (strict_parsing: false, which falls back to the last
  integer in the message); used only to measure agreement with MathArena's released labels.
"""
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "matharena_parser"))

USER_MARKER = "to=user<|message|>"
END_MARKERS = ("<|eot|>", "<|eom|>", "<|end_of_text|>")


def user_message(raw: str):
    """The last to=user message of a raw Muse response (special tokens kept), or None."""
    if USER_MARKER not in raw:
        return None
    content = raw.rsplit(USER_MARKER, 1)[1]
    for end in END_MARKERS:
        content = content.split(end, 1)[0]
    return content.strip()


QWEN_THINK_END = "</think>"
QWEN_END_MARKERS = ("<|im_end|>", "<|endoftext|>")


def qwen_answer(raw: str):
    """The answer of a raw Qwen-format response (special tokens kept): the text after the last </think> up to
    <|im_end|>, or None if the response never closed its thinking (DECODING_CONTRACT_QWEN.md §5)."""
    if QWEN_THINK_END not in raw:
        return None
    content = raw.rsplit(QWEN_THINK_END, 1)[1]
    for end in QWEN_END_MARKERS:
        content = content.split(end, 1)[0]
    return content.strip()


def _grade(text, gold, strict):
    from loguru import logger
    logger.remove()
    from matharena.parser import check_answers, extract_answer, parse_answer
    list_answer = "," in gold
    answer, _ = extract_answer(text, strict_parsing=strict, parse=True, list_answer=list_answer)
    typed_gold, _ = parse_answer(gold, list_answer=list_answer)
    return str(answer) if answer is not None else None, bool(check_answers(answer, typed_gold))


def grade_text(text, gold, strict=True):
    """(parsed answer or None, correct) for an answer message; None text scores wrong."""
    if not text:
        return None, False
    try:
        return _grade(text, gold, strict)
    except TimeoutError:
        raise
    except Exception:  # noqa: BLE001 (a parser crash is a wrong answer)
        return None, False


def _alarm(signum, frame):
    raise TimeoutError("grading took too long")


def _worker(args):
    import signal
    key, text, gold, strict = args
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(45)  # frees the worker if sympy hangs; grade_text then scores it wrong
    try:
        return key, grade_text(text, gold, strict), "ok"
    except TimeoutError:
        return key, (None, False), "timeout"
    finally:
        signal.alarm(0)


def grade_many(jobs, procs=16, timeout=60):
    """jobs: list of (key, text, gold, strict). Returns {key: (answer, correct, status)}; status is "ok" or
    "timeout" (sympy can hang on odd expressions; a timeout scores wrong and is reported)."""
    out = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs, maxtasksperchild=200) as pool:
        pending = [(j[0], pool.apply_async(_worker, (j,))) for j in jobs]
        for key, res in pending:
            try:
                _, (ans, ok), status = res.get(timeout=timeout)
                out[key] = (ans, ok, status)
            except mp.TimeoutError:
                out[key] = (None, False, "timeout")
    return out
