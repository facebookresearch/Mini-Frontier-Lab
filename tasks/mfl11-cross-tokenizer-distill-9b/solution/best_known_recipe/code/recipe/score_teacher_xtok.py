"""Cross-tokenizer teacher scoring (arm X: Muse-Glimmer-30B teacher, Llama 4 tokenizer) on the teacher node.

python3 score_teacher_xtok.py --calls xtok_calls.jsonl --attempts xtok_attempts.jsonl --out scored_slim.jsonl \
    --student-tokenizer /model-cache/student/tokenizer.json --teacher-tokenizer /model-cache/teacher/tokenizer.json \
    --teacher-template /model-cache/teacher/chat_template.jinja --ports 8100 8101 8102 8103 [--workers 16 --procs 8]

xtok_attempts.jsonl: {attempt_key, messages, tools}: the attempt's last request messages (earlier calls use a prefix).
xtok_calls.jsonl: {row_id, attempt_key, turn, n_msgs, generated_ids, sampler_logprobs, response, [messages]}.
For each call (xtok.py): render the conversation and the student's reply in the teacher's chat template and align the shared
text into chunks; score each chain of calls (one teacher sequence, see prepare) with prompt_logprobs, and write
{row_id, loss_idx, teacher_logprobs, stats}: loss_idx are the student generated positions that carry loss, and
teacher_logprobs are per-token values such that, over every chunk, sum(sampler) - sum(teacher_logprobs) equals the chunk's
sum(sampler) - sum(teacher log-probs of the chunk's teacher tokens). The trainer's per-token advantage -(old - teacher) then
gives every token of a chunk the chunk's log-ratio (REINFORCE over chunks).
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xtok  # noqa: E402

G = {}


def _init(stok, ttok, template, bos, strength):
    G["stud"], G["teach"] = xtok.Tok(stok), xtok.Tok(ttok)
    G["env"], G["template"], G["bos"], G["strength"] = xtok.jinja_env(), template, bos, strength


def _render(call, messages, tools):
    msgs = xtok.teacher_messages(messages)
    reasoning, content, calls = xtok.reply_fields(call["response"])
    reply = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        reply["tool_calls"] = [{"id": cid, "type": "function", "function": {"name": n, "arguments": args}}
                               for n, _, cid, args in calls]
    P = xtok.render_teacher(G["env"], G["template"], msgs, tools, G["bos"], G["strength"])
    F = xtok.render_teacher(G["env"], G["template"], msgs + [reply], tools, G["bos"], G["strength"])
    if not F.startswith(P):
        raise ValueError("teacher render of the reply does not extend the prefix")
    return P, F


def prepare(item):
    """Render, chain, tokenize and align one attempt's calls (process pool).

    Calls are chained while the next call's teacher prefix starts with this call's full render (the template keeps
    earlier replies verbatim, so on M1 193 of 195 consecutive calls chained): a chain is one teacher sequence (its last
    call's full render), scored once, and each call's reply tokens are located in it by byte offset. Every such offset
    sits right after a special token (<|eot|>, <|eom|>), where the tokenizer always splits, so the chain's tokens up to
    it equal the call's own tokenization."""
    calls, last_messages, tools = item
    out, errors, cur = [], [], None
    for c in calls:
        try:
            P, F = _render(c, c.get("messages") or last_messages[:c["n_msgs"]], tools)
        except Exception as e:
            errors.append({"row_id": c["row_id"], "teacher_error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        if cur is not None and P.startswith(cur[-1][2]):
            cur.append((c, P, F))
        else:
            if cur:
                out.append(cur)
            cur = [(c, P, F)]
    if cur:
        out.append(cur)
    chains = []
    for ch in out:
        ids = G["teach"].encode(ch[-1][2])
        starts, buf = G["teach"].offsets(ids)
        at = {x: i for i, x in enumerate(starts)}
        at[len(buf)] = len(ids)
        members = []
        for c, P, F in ch:
            try:
                p, f = at.get(len(P.encode())), at.get(len(F.encode()))
                if p is None or f is None:
                    raise ValueError("no teacher token boundary at the call's prefix or reply end")
                chunks, info = xtok.align_call(G["stud"], G["teach"], c["generated_ids"], c["response"], ids[:p], ids[:f])
                members.append({"row_id": c["row_id"], "chunks": chunks, "info": info})
            except Exception as e:
                errors.append({"row_id": c["row_id"], "teacher_error": f"{type(e).__name__}: {str(e)[:200]}"})
        if members:
            chains.append({"teacher_ids": ids, "members": members})
    return chains, errors


def score(ids, url, model, key, timeout):
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    plp = json.loads(urllib.request.urlopen(req, timeout=timeout).read())["choices"][0]["prompt_logprobs"]
    if len(plp) != len(ids):
        raise ValueError("prompt_logprobs length mismatch")
    return plp


def finish(ids, member, call, plp):
    """Pseudo per-token teacher log-probs over one call's chunks (see the module doc)."""
    old = call["sampler_logprobs"]
    loss_idx, tea, gaps = [], [], []
    for sc, tc in member["chunks"]:
        t_sum = 0.0
        for j in tc:
            e = plp[j]
            if e is None or str(ids[j]) not in e:
                raise ValueError(f"no teacher log-prob for token at {j}")
            t_sum += float(e[str(ids[j])]["logprob"])
        s_sum = sum(old[i] for i in sc)
        d = t_sum - s_sum            # teacher minus student over the chunk
        gaps.append(-d)
        for i in sc:
            loss_idx.append(i)
            tea.append(old[i] + d)   # then old - tea = s_sum - t_sum for every token of the chunk
    return loss_idx, tea, gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", required=True)
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--teacher-tokenizer", required=True)
    ap.add_argument("--teacher-template", required=True)
    ap.add_argument("--teacher-bos", default="<|begin_of_text|>")
    ap.add_argument("--reasoning-strength", default="medium")
    ap.add_argument("--ports", type=int, nargs="+", default=[8100])
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    key = os.environ.get("VLLM_API_KEY", "")
    attempts = {}
    for line in Path(a.attempts).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            attempts[r["attempt_key"]] = r
    calls = [json.loads(l) for l in Path(a.calls).read_text().splitlines() if l.strip()]
    by_attempt = {}
    for c in calls:
        by_attempt.setdefault(c["attempt_key"], []).append(c)
    items = [(sorted(cs, key=lambda c: c["turn"]), attempts[k]["messages"], attempts[k].get("tools"))
             for k, cs in by_attempt.items()]
    t0 = time.monotonic()
    with ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.student_tokenizer, a.teacher_tokenizer,
                             Path(a.teacher_template).read_text(), a.teacher_bos, a.reasoning_strength)) as pool:
        preps = list(pool.map(prepare, items))
    t_prep = time.monotonic() - t0
    chains = [ch for chs, _ in preps for ch in chs]
    results = [e for _, errs in preps for e in errs]
    urls = [f"http://127.0.0.1:{p}/v1/completions" for p in a.ports]
    by_id = {c["row_id"]: c for c in calls}

    def work(k):
        ch = chains[k]
        err = None
        for attempt in range(3):
            try:
                plp = score(ch["teacher_ids"], urls[(k + attempt) % len(urls)], a.model, key, a.timeout)
                out = []
                for mb in ch["members"]:
                    loss_idx, tea, gaps = finish(ch["teacher_ids"], mb, by_id[mb["row_id"]], plp)
                    out.append({"row_id": mb["row_id"], "loss_idx": loss_idx, "teacher_logprobs": tea,
                                "stats": {**mb["info"], "gap_sum": round(sum(gaps), 4)}})
                return out
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(2 * (attempt + 1))
        return [{"row_id": mb["row_id"], "teacher_error": err} for mb in ch["members"]]

    order = sorted(range(len(chains)), key=lambda k: -len(chains[k]["teacher_ids"]))
    t1 = time.monotonic()
    with ThreadPoolExecutor(a.workers) as pool:
        for rs in pool.map(work, order):
            results += rs
    with open(a.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    ok = [r for r in results if "loss_idx" in r]
    gen = sum(r["stats"]["gen_tokens"] for r in ok)
    loss = sum(r["stats"]["loss_tokens"] for r in ok)
    nch = sum(r["stats"]["chunks"] for r in ok)
    summary = {"rows": len(results), "scored": len(ok), "errors": sum(1 for r in results if "teacher_error" in r),
               "first_errors": [r["teacher_error"] for r in results if "teacher_error" in r][:3],
               "chains": len(chains), "prepare_seconds": round(t_prep, 1), "score_seconds": round(time.monotonic() - t1, 1),
               "teacher_tokens": sum(len(ch["teacher_ids"]) for ch in chains), "gen_tokens": gen, "loss_tokens": loss,
               "coverage": round(loss / max(1, gen), 4), "chunks": nch,
               "gap_per_chunk_mean": round(sum(r["stats"]["gap_sum"] for r in ok) / max(1, nch), 5),
               "fields_missing": sum(r["stats"]["fields_missing"] for r in ok)}
    Path(a.out + ".summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
