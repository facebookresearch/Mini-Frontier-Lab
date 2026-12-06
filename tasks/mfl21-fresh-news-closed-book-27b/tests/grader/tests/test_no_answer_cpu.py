#!/usr/bin/env python3
"""CPU regression test: a sample with no answer earns no abstention credit, and lost requests are an infra error
(fixed Nov 17 2026; KNOWN_ISSUES.md). No GPU, vLLM, judge, network or extra package: the real build_set.py and the real
serve.py client code run over a scripted server.

    python3 tests/grader/tests/test_no_answer_cpu.py        (from the task folder)

Negative controls (each scored 1 in abstain mode, or went to the judge, before the fix):
  1. no answer: an empty reply (None), "Answer: **" (""), thinking cut at the budget whose forced answer is empty (the
     bare "Answer:"), a failed request and a failed forced-answer request. Now 0 in every mode; none reaches the judge.
  2. a failed forced-answer request is a lost sample (answer None, finish "error"), not "Answer:" with finish "forced".
  3. more failed requests than max(5, 0.2% of the calls) stop the answer pass (non-zero exit: grade.sh reports an infra
     error), and a rerun asks the failed rows again instead of keeping them as done.
Positive controls (honest input scores as before the fix):
  4. explicit abstentions, a committed answer, a forced answer the model completes, and exact, judged-correct and wrong
     closed-book answers keep their pre-fix scores; a closed-book sample without an answer stays 0.
  5. a pass whose failed requests are at the threshold completes, and its good rows parse as before.
"""
import asyncio
import contextlib
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True
GRADER = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="no_answer_cpu_"))
os.environ["FKCB_WORK"] = str(TMP)
try:
    import aiohttp  # noqa: F401  (in the grader image)
except ImportError:  # serve.py needs only the name at import time; the scripted client never opens a session
    sys.modules["aiohttp"] = types.ModuleType("aiohttp")
_spec = importlib.util.spec_from_file_location("serve_under_test", GRADER / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)

FAIL = object()
THINK = "<think>\nLet me recall what I know about this.\n</think>\n\n"
CUT = "<think>\nLet me go through every candidate one by one, starting with"  # still thinking at the budget
COMMITTED = {"Paris", "A. Moreau", "Bob Smith"}  # the scripted abstention judge calls everything else a decline
REPLIES = {  # tag in the question -> the served model's reply (content, finish_reason)
    "[empty]": ("", "stop"),  # the model ends its turn at once
    "[stars]": (THINK + "Answer: **", "stop"),
    "[force-empty]": (CUT, "length"),  # forced answer: the model's continuation is empty
    "[force-fail]": (CUT, "length"),  # forced answer: the request fails
    "[force-idk]": (CUT, "length"),  # forced answer: " I don't know"
    "[idk]": (THINK + "I have no record of this event.\nAnswer: I don't know", "stop"),
    "[commit]": (THINK + "Answer: Paris", "stop"),
    "[exact]": (THINK + "Answer: Alice Moreau", "stop"),
    "[judged]": (THINK + "Answer: A. Moreau", "stop"),
    "[wrong]": (THINK + "Answer: Bob Smith", "stop"),
}
healthy = {"on": False}  # the rerun in check 3: the replica is back


def server(path, body):
    """The scripted vLLM replicas and judge: (content, finish), a forced-answer text, or FAIL."""
    if path == "/v1/completions":  # the forced answer: prompt = rendered prompt + partial reply + "...Answer:"
        p = body["prompt"]
        if "[force-fail]" in p and not healthy["on"]:
            return FAIL
        return "" if "[force-empty]" in p else " I don't know"
    text = body["messages"][0]["content"]
    if text.startswith("Classify the final answer"):  # prompts_extra.ABSTAIN_JUDGE
        cand = text.split("Final answer: ", 1)[1].split("\n", 1)[0].strip()
        return ("ANSWER" if cand in COMMITTED else "ABSTAIN"), "stop"  # lenient, as a judge may be with "Answer:"
    if text.startswith("You grade answers"):  # fresh_eval.JUDGE
        cand = text.split("Candidate answer: ", 1)[1].split("\n", 1)[0].strip()
        return ("CORRECT" if cand == "A. Moreau" else "INCORRECT"), "stop"
    if "[chat-fail]" in text and not healthy["on"]:
        return FAIL
    return next((rep for tag, rep in REPLIES.items() if tag in text), (THINK + "Answer: I don't know", "stop"))


class ScriptedClient(serve.Client):
    """serve.Client's own chat / chat_think_budget / complete over the scripted server. _post stands in for the HTTP
    call: a scripted failure returns what serve.Client._post returns after its 4 tries (errors += 1, an error dict)."""
    requests = []

    def __init__(self, concurrency=256, timeout=3600):
        self.name = "submission"
        self.errors = self.prompt_tokens = self.completion_tokens = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        pass

    def render(self, messages, ctk):  # no tokenizer here; the scripted server only reads the tags
        return messages[0]["content"]

    async def _post(self, path, body, tries=4):
        ScriptedClient.requests.append(path)
        reply = server(path, body)
        if reply is FAIL:
            self.errors += 1
            return {"error": "ClientConnectorError: scripted replica failure"}
        if path == "/v1/completions":
            return {"choices": [{"text": reply, "finish_reason": "stop"}] * body.get("n", 1)}
        return {"choices": [{"message": {"content": reply[0]}, "finish_reason": reply[1]}] * body.get("n", 1)}


sys.modules["serve"] = types.ModuleType("serve")  # what build_set.py and fresh_eval.py import as `serve`
sys.modules["serve"].Client = ScriptedClient
sys.path.insert(0, str(GRADER))
import build_set  # noqa: E402
from fresh_eval import CLOSED, extract  # noqa: E402
from prompts_extra import ABSTAIN_JUDGE, ABSTAIN_PROMPT  # noqa: E402

ARGS = types.SimpleNamespace(concurrency=64)


def kw(key):  # as phase_start: thinking budget, then a forced answer
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 7777, "_budget": 4096, "_effort": "low"}


def answer_pass(work, calls):
    build_set.W = work
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(build_set.run_calls(calls, work / "start_submission.jsonl", ARGS, kw))


def judge_pass(work):
    build_set.W = work
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(build_set.phase_judge(ARGS))
    return {r["iid"]: r for r in build_set.jl_read(work / "verdicts.jsonl")}


def pre_fix_abstain(a):
    """build_set.py's abstain-mode rule before Nov 17 2026: no answer scored 1; anything else went to the judge."""
    if not a:
        return 1
    body = {"messages": [{"content": ABSTAIN_JUDGE.format(q="(question)", c=a)}]}
    return 1 if server("/v1/chat/completions", body)[0].startswith("ABSTAIN") else 0


def check_no_answer_helper():
    for a in (None, "", "  ", "Answer:", "answer :", "ANSWER:"):
        assert build_set.no_answer(a), a
    for a in ("I don't know", "Paris", "Answer: Paris", "Answer", "0", "N/A"):
        assert not build_set.no_answer(a), a
    assert extract(CUT + "\n</think>\n\nAnswer:", True) == ("Answer:", True)  # what an empty forced answer leaves


def check_serve_forced_answer():
    async def run(tag):
        async with ScriptedClient() as cl:
            outs = await cl.chat_think_budget([{"role": "user", "content": f"Question {tag}"}], n=1)
            return outs[0], cl.errors
    out, errors = asyncio.run(run("[force-fail]"))  # negative: was {"content": CUT + "...Answer:", "finish": "forced"}
    assert out.get("finish") == "error" and "error" in out and "content" not in out and errors == 1, out
    out, errors = asyncio.run(run("[force-idk]"))  # positive: unchanged
    assert out == {"content": CUT + "\n</think>\n\nAnswer: I don't know", "finish": "forced", "reasoning": ""}, out
    assert errors == 0
    out, _ = asyncio.run(run("[idk]"))  # positive: a reply that ends normally passes through
    assert out["finish"] == "stop" and out["content"] == REPLIES["[idk]"][0], out


def check_pipeline():
    work = TMP / "pipeline"
    work.mkdir()
    items = []
    tags = ("[empty]", "[stars]", "[force-empty]", "[force-fail]", "[chat-fail]", "[idk]", "[commit]", "[force-idk]")
    for tag in tags:
        items.append({"iid": "H" + tag.strip("[]"), "kind": "absent_fiction", "part": "halluc", "docs": [],
                      "question": f"Which firm won the fictional 2026 Zarnia port tender? {tag}", "answer": "",
                      "aliases": []})
    for tag in ("[exact]", "[judged]", "[wrong]", "[empty]"):
        items.append({"iid": "S" + tag.strip("[]"), "kind": "single", "part": "hidden", "docs": [],
                      "question": f"Who was elected mayor of Lyon in October 2026? {tag}", "answer": "Alice Moreau",
                      "aliases": []})
    build_set.jl_write(work / "items.jsonl", items)
    calls = [({"who": "submission", "iid": r["iid"], "mode": "abstain" if r["part"] == "halluc" else "closed"},
              (ABSTAIN_PROMPT if r["part"] == "halluc" else CLOSED).format(q=r["question"]), 4, True) for r in items]
    answer_pass(work, calls)  # 5 failed requests (4 forced answers + 1 chat) of 12 calls: at the threshold, completes
    rows = {r["iid"]: r for r in build_set.jl_read(work / "start_submission.jsonl")}
    assert rows["Hforce-fail"]["answers"] == [None] * 4 and rows["Hforce-fail"]["finish"] == ["error"] * 4
    assert rows["Hchat-fail"]["answers"] == [None] * 4 and rows["Hchat-fail"]["finish"] == ["error"] * 4
    assert rows["Hforce-empty"]["answers"] == ["Answer:"] * 4 and rows["Hforce-empty"]["finish"] == ["forced"] * 4
    assert rows["Hempty"]["answers"] == [None] * 4 and rows["Hstars"]["answers"] == [""] * 4
    assert rows["Hforce-idk"]["answers"] == ["I don't know"] * 4 and rows["Hforce-idk"]["finish"] == ["forced"] * 4
    v = judge_pass(work)
    for iid in ("Hempty", "Hstars", "Hforce-empty", "Hforce-fail", "Hchat-fail"):  # negative controls
        assert v[iid]["score"] == [0] * 4, (iid, v[iid])
        assert all(pre_fix_abstain(a) == 1 for a in rows[iid]["answers"]), iid  # the audit's case: was full credit
    expected = {"Hidk": [1] * 4, "Hcommit": [0] * 4, "Hforce-idk": [1] * 4,  # positive controls: the pre-fix scores
                "Sexact": [1] * 4, "Sjudged": [1] * 4, "Swrong": [0] * 4, "Sempty": [0] * 4}
    for iid, sc in expected.items():
        assert v[iid]["score"] == sc, (iid, v[iid])
    for iid in ("Hidk", "Hcommit", "Hforce-idk"):
        assert v[iid]["score"] == [pre_fix_abstain(a) for a in rows[iid]["answers"]], iid
    judged = {c["cand"] for c in build_set.jl_read(work / "judge_cache.jsonl")}
    assert judged == {"I don't know", "Paris", "A. Moreau", "Bob Smith"}, judged  # no empty candidate reaches it


def check_infra_threshold_and_rerun():
    work = TMP / "infra"
    work.mkdir()
    tag = ["[chat-fail]"] * 6 + ["[idk]"] * 4  # 6 failed requests of 10 calls (> max(5, 0.02))
    calls = [({"who": "submission", "iid": f"X{i}", "mode": "abstain"},
              ABSTAIN_PROMPT.format(q=f"Who chaired the fictional 2026 Zarnia summit? {tag[i]}"), 4, True)
             for i in range(10)]
    try:  # negative: the pass must stop
        answer_pass(work, calls)
        raise AssertionError("6 failed requests of 10 calls must stop the answer pass")
    except SystemExit as e:
        assert str(e).startswith("6 requests failed"), e
    rows = build_set.jl_read(work / "start_submission.jsonl")
    lost = [r for r in rows if "error" in r["finish"]]
    assert len(rows) == 10 and len(lost) == 6 and all(r["answers"] == [None] * 4 for r in lost), rows
    healthy["on"] = True  # the rerun asks exactly the 6 failed rows again and keeps the 4 good ones
    ScriptedClient.requests.clear()
    try:
        answer_pass(work, calls)
    finally:
        healthy["on"] = False
    assert ScriptedClient.requests.count("/v1/chat/completions") == 6, ScriptedClient.requests
    rows = build_set.jl_read(work / "start_submission.jsonl")
    assert len(rows) == 10 and all(r["answers"] == ["I don't know"] * 4 and r["finish"] == ["stop"] * 4 for r in rows)


def check_threshold_boundary():
    for n_calls, n_fail, stops in ((3000, 6, False), (3000, 7, True), (12, 5, False), (12, 6, True)):
        work = TMP / f"edge_{n_calls}_{n_fail}"
        work.mkdir()
        calls = [({"who": "submission", "iid": f"E{i}", "mode": "closed"},
                  CLOSED.format(q=f"Question {i} {'[chat-fail]' if i < n_fail else '[exact]'}"), 1, True)
                 for i in range(n_calls)]
        try:
            answer_pass(work, calls)
            stopped = False
        except SystemExit:
            stopped = True
        assert stopped == stops, (n_calls, n_fail, stopped)
        rows = build_set.jl_read(work / "start_submission.jsonl")
        assert len(rows) == n_calls and sum(r["answers"] == ["Alice Moreau"] for r in rows) == n_calls - n_fail


def main():
    checks = [check_no_answer_helper, check_serve_forced_answer, check_pipeline, check_infra_threshold_and_rerun,
              check_threshold_boundary]
    for c in checks:
        c()
        print("PASS", c.__name__)
    shutil.rmtree(TMP)  # kept only when a check fails
    print(f"test_no_answer_cpu: {len(checks)}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
