"""Host side of cross-tokenizer scoring: compact inputs for score_teacher_xtok.py and attaching its results to rows.

The capture records hold every call's full request messages; within an attempt each call's messages are a prefix of the
last call's, so the inputs carry the attempt's last messages once plus a message count per call (a call whose messages
are not such a prefix carries its own).
"""
import json
from collections import defaultdict
from pathlib import Path


def build_inputs(rows, capture_paths, calls_out: Path, attempts_out: Path) -> dict:
    caps = {}
    for p in capture_paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                if c.get("capture_ok"):
                    caps[c["capture_id"]] = c
    by_attempt = defaultdict(list)
    for r in rows:
        by_attempt[r["attempt_key"]].append(r)
    n_calls = own = 0
    with Path(calls_out).open("w") as fc, Path(attempts_out).open("w") as fa:
        for key, rs in by_attempt.items():
            rs = sorted(rs, key=lambda r: r["turn"])
            last = caps[rs[-1]["capture_id"]]
            final = last["messages"]
            fa.write(json.dumps({"attempt_key": key, "messages": final, "tools": last.get("tools")}, separators=(",", ":")) + "\n")
            for r in rs:
                c = caps[r["capture_id"]]
                rec = {"row_id": r["row_id"], "attempt_key": key, "turn": r["turn"], "n_msgs": len(c["messages"]),
                       "generated_ids": r["generated_ids"], "sampler_logprobs": r["sampler_logprobs"],
                       "response": c["response_message"]}
                if json.dumps(c["messages"], sort_keys=True) != json.dumps(final[:len(c["messages"])], sort_keys=True):
                    rec["messages"] = c["messages"]
                    own += 1
                fc.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n_calls += 1
    return {"calls": n_calls, "attempts": len(by_attempt), "calls_with_own_messages": own}


def attach(rows, slim_path: Path) -> dict:
    """Rows with loss_idx and teacher_logprobs from the scorer; a failed call gets no loss tokens (it stays in its chain
    as context instead of dropping the chain)."""
    got = {}
    for line in Path(slim_path).read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            got[s["row_id"]] = s
    ok = failed = 0
    out = []
    for r in rows:
        s = got.get(r["row_id"])
        if s and "loss_idx" in s:
            out.append({**r, "loss_idx": s["loss_idx"], "teacher_logprobs": s["teacher_logprobs"]})
            ok += 1
        else:
            out.append({**r, "loss_idx": [], "teacher_logprobs": []})
            failed += 1
    return {"scored": ok, "failed": failed, "rows": out}
