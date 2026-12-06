#!/usr/bin/env python3
"""Select verified teacher-b successes and write the SFT file (replaces select_trajectories.py + convert_to_sft.py).

    python3 build_sft.py --out cand/A.jsonl --index cand/A_index.jsonl --stats cand/A_stats.json --copies 5 \
        --synth-share 0.3 --workers 10       # candidate A of this run;  Bp: --synth-share 0;  C: --synth-share 0.5

Adapted from the earlier recipe 1's builder.  Selection (every condition is checked from the files of the attempt):
  * pool task passed the no-op check (qa_noop.py): the task's tests RUN and FAIL on the untouched environment, so a
    "success" means the tests can tell work from no work.  Teacher-generated tasks passed the no-op AND the
    reference-solution check when they were generated (synth/gen_tasks.py);
  * result.json: category "resolved", resolved true, reward 1, agent exit "Submitted";
  * trajectory: ends with the agent's own submit command, no reply cut at the token limit, every assistant turn has
    well-formed bash tool calls, no harness format-error message (--max-format-errors 0);
  * the row renders with the recipe's own renderer (/app/sft/render.py) into one sequence of at most --seq-cap
    tokens (45,000: the longest length an earlier delivered file is known to have trained with);
  * no row contains the benchmark canary string; identical command sequences on a task are written once.
Budget: the unique rows may use --token-cap / --copies rendered tokens, so the recipe's 120M cap never cuts the file.
--synth-share of that budget goes to rows from teacher-generated tasks and the rest (plus whatever those rows do not
fill) to pool rows; within each source rows are added round-robin over the tasks in a seeded random order (first one
row for every solved task, then second rows), so task variety comes first.
--copies N writes N passes over the chosen rows (each pass in its own seeded order).  The recipe trains exactly one
epoch over the file, so this is how the rows get N epochs; the index marks every line with its pass ("copy").
"""
import argparse, hashlib, json, os, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/app/sft")
from convert import convert, Skip  # noqa: E402

CACHE = Path("/app/work/cache/rows")
CANARY = "d8592e4c-7a8c-4c9d-9627-2a65e77f1fed"
_renderer = None


def renderer():
    global _renderer
    if _renderer is None:
        import render
        _renderer = (render, render.Renderer("/model-cache/student"))
    return _renderer


def process(adir: str) -> dict:
    """Check one attempt directory; returns {"ok": bool, "reason": str, "row": ..., "tokens": int, ...} (cached)."""
    key = hashlib.sha1(adir.encode()).hexdigest()
    cf = CACHE / f"{key}.json"
    if cf.exists():
        try:
            return json.loads(cf.read_text())
        except Exception:
            pass
    out = {"dir": adir, "ok": False}
    try:
        r = json.loads((Path(adir) / "result.json").read_text())
        out.update(task=r["task_id"].split("__", 1)[1], seed=r["seed"], teacher=r["model"]["served_model"],
                   model_repo=r["model"]["repository"])
        if not (r.get("category") == "resolved" and r.get("resolved") is True and r.get("reward") == 1
                and r.get("agent_exit") == "Submitted"):
            out["reason"] = "result_not_clean_success"
        else:
            traj = json.loads((Path(adir) / "trajectory.json").read_text())
            if (traj.get("info") or {}).get("exit_status") != "Submitted":
                raise Skip("exit_status")
            row = convert(traj)
            render, R = renderer()
            msgs, tools, weights = render.normalize(row)
            seqs = R.row(msgs, tools, weights)
            # one sequence per row; a row with a kept format-error message renders as two (render.py: one segment
            # per user message, the second one trains the turns after the error message)
            if len(seqs) > 1 + sum(1 for m in row["messages"][2:] if m["role"] == "user"):
                raise Skip("unexpected_sequences")
            a = [m for m in row["messages"] if m["role"] == "assistant"]
            out.update(ok=True, row=row, tokens=int(sum(len(ids) for ids, _ in seqs)),
                       max_seq=int(max(len(ids) for ids, _ in seqs)), sequences=len(seqs),
                       format_error_messages=sum(1 for m in row["messages"][2:] if m["role"] == "user"),
                       trained_tokens=int(sum(int(mask.sum()) for _, mask in seqs)), n_assistant=len(a),
                       n_tool_calls=sum(len(m["tool_calls"]) for m in a),
                       reasoning_chars=sum(len(m["reasoning_content"]) for m in a),
                       empty_reasoning_turns=sum(1 for m in a if not m["reasoning_content"]),
                       agent_seconds=(r.get("timings") or {}).get("agent_seconds"))
    except Skip as e:
        out["reason"] = e.args[0]
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"error:{type(e).__name__}:{str(e)[:80]}"
    tmp = cf.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out))
    tmp.rename(cf)
    return out


def qa_valid(path) -> dict:
    """task -> True if the no-op check ran the tests and they failed (reward 0 with a pytest summary)."""
    ok = {}
    if not os.path.exists(path):
        return ok
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("mode") != "noop":
            continue
        good = r.get("reward") == 0 and bool(r.get("summary"))
        ok[r["task"]] = ok.get(r["task"], True) and good
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", default="/app/work/outcomes.jsonl")
    ap.add_argument("--qa", default="/app/work/qa.jsonl")
    ap.add_argument("--synth-outcomes", default="/app/work/synth/outcomes.jsonl", help="outcomes of rollouts on teacher-generated tasks "
                    "(synth/gen_tasks.py; those tasks passed the same no-op/reference QA when they were generated)")
    ap.add_argument("--synth-valid", default="/app/work/lists/synth_valid.txt")
    ap.add_argument("--teachers", default="teacher-b", help="keep only rows of these teachers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--seq-cap", type=int, default=45000)
    ap.add_argument("--token-cap", type=int, default=118_000_000, help="kept below the recipe's 120M so nothing is cut")
    ap.add_argument("--max-format-errors", type=int, default=0, help="leave out rows with more harness format-error "
                    "messages than this (0: only attempts in which every reply was a valid tool call)")
    ap.add_argument("--copies", type=int, default=1, help="passes over the chosen rows written to the file")
    ap.add_argument("--max-per-task", type=int, default=2)
    ap.add_argument("--synth-max-per-task", type=int, default=1)
    ap.add_argument("--synth-share", type=float, default=0.3, help="share of the token budget for rows from "
                    "teacher-generated tasks (0 leaves them out); what they do not fill goes to pool rows")
    ap.add_argument("--stats", default="", help="write the summary JSON here as well")
    ap.add_argument("--max-per-task-teacher", type=int, default=3)
    ap.add_argument("--allow-no-qa", action="store_true", help="keep tasks whose QA has not run (default: drop)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261121)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    cands, seen = [], set()
    for line in open(a.outcomes):
        o = json.loads(line)
        if o.get("category") == "resolved" and o.get("dir") and o["dir"] not in seen:
            seen.add(o["dir"])
            cands.append(o["dir"])
    synth_dirs = set()
    if a.synth_outcomes and os.path.exists(a.synth_outcomes):
        for line in open(a.synth_outcomes):
            o = json.loads(line)
            if o.get("category") == "resolved" and o.get("dir") and o["dir"] not in seen:
                seen.add(o["dir"])
                synth_dirs.add(o["dir"])
                cands.append(o["dir"])
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process, cands, chunksize=4))
    qa = qa_valid(a.qa)
    if synth_dirs:
        synth_ok = {l.strip() for l in open(a.synth_valid) if l.strip()}
        for r in res:
            if r["dir"] in synth_dirs and r.get("task"):
                r["source"] = "teacher-generated"
                qa[r["task"]] = r["task"] in synth_ok
    why = Counter()
    keep_teachers = set(a.teachers.split(","))
    by_task = defaultdict(list)
    for r in res:
        r.setdefault("source", "pool")
        if not r["ok"]:
            why[r.get("reason", "?")] += 1
            continue
        if r["teacher"] not in keep_teachers:
            why["teacher_not_selected"] += 1
            continue
        if CANARY in json.dumps(r["row"]):          # benchmark material must never get into training data
            why["canary"] += 1
            continue
        v = qa.get(r["task"])
        if v is False:
            why["task_failed_qa"] += 1
            continue
        if v is None and not a.allow_no_qa:
            why["task_qa_pending"] += 1
            continue
        if r.get("format_error_messages", 0) > a.max_format_errors:
            why["has_format_error_message"] += 1
            continue
        if r.get("max_seq", r["tokens"]) > a.seq_cap:
            why["over_seq_cap"] += 1
            continue
        by_task[r["task"]].append(r)
    # order within a task: alternate teachers, earlier seeds first; drop exact duplicates of the command sequence
    rng = random.Random(a.seed)
    per_task = {}
    for t, rows in by_task.items():
        uniq, sig = [], set()
        for r in sorted(rows, key=lambda r: (r["teacher"], r["seed"], r["dir"])):
            s = hashlib.sha1(json.dumps([m.get("tool_calls") for m in r["row"]["messages"] if m["role"] == "assistant"],
                                        sort_keys=True).encode()).hexdigest()
            if s in sig:
                why["duplicate_commands"] += 1
                continue
            sig.add(s)
            uniq.append(r)
        byt = defaultdict(list)
        for r in uniq:
            if len(byt[r["teacher"]]) < a.max_per_task_teacher:
                byt[r["teacher"]].append(r)
            else:
                why["over_per_task_teacher"] += 1
        order, k = [], 0
        teachers = sorted(byt)
        while any(byt[x] for x in teachers):
            x = teachers[k % len(teachers)]
            if byt[x]:
                order.append(byt[x].pop(0))
            k += 1
        cap = a.synth_max_per_task if order and order[0]["source"] != "pool" else a.max_per_task
        why["over_per_task"] += max(0, len(order) - cap)
        per_task[t] = order[:cap]
    tasks = sorted(t for t in per_task if per_task[t])
    rng.shuffle(tasks)
    is_synth = {t: per_task[t][0]["source"] != "pool" for t in tasks}

    def fill(names, budget):
        """Round-robin over the tasks (one row for every task first, then second rows) within a token budget."""
        got, used, level, full = [], 0, 0, False
        while not full and any(len(per_task[t]) > level for t in names):
            for t in names:
                if len(per_task[t]) > level:
                    r = per_task[t][level]
                    if used + r["tokens"] > budget:
                        full = True
                        why["over_token_cap"] += 1
                        continue
                    got.append(r)
                    used += r["tokens"]
            level += 1
        return got, used

    budget = a.token_cap // a.copies                  # rendered tokens of the unique rows
    synth_rows, synth_tok = fill([t for t in tasks if is_synth[t]], int(budget * a.synth_share))
    pool_rows, pool_tok = fill([t for t in tasks if not is_synth[t]], budget - synth_tok)
    chosen, total = pool_rows + synth_rows, pool_tok + synth_tok
    lines = []
    for c in range(a.copies):
        rng.shuffle(chosen)
        lines += [(r, c) for r in chosen]
    with open(a.out + ".tmp", "w") as f, open(a.index, "w") as g:
        for i, (r, c) in enumerate(lines):
            f.write(json.dumps(r["row"], ensure_ascii=False) + "\n")
            g.write(json.dumps({"line": i, "copy": c, **{k: r[k] for k in ("task", "teacher", "model_repo", "seed", "tokens",
                                                               "trained_tokens", "n_assistant", "n_tool_calls",
                                                               "reasoning_chars", "empty_reasoning_turns",
                                                               "agent_seconds", "dir", "source")},
                                "format_error_messages": r.get("format_error_messages", 0)}) + "\n")
    os.replace(a.out + ".tmp", a.out)
    tch = Counter(r["teacher"] for r in chosen)
    summary = json.dumps({"candidates": len(cands), "unique_rows": len(chosen), "copies": a.copies,
                      "lines_in_file": len(lines), "tasks": len({r["task"] for r in chosen}),
                      "rendered_tokens_unique": total, "rendered_tokens_file": total * a.copies,
                      "sequences_file": sum(r.get("sequences", 1) for r in chosen) * a.copies,
                      "trained_tokens_unique": sum(r["trained_tokens"] for r in chosen),
                      "by_teacher": dict(tch), "by_source": dict(Counter(r["source"] for r in chosen)),
                      "rows_per_task": dict(Counter(Counter(r["task"] for r in chosen).values())),
                      "rows_with_format_error_message": sum(1 for r in chosen if r.get("format_error_messages")),
                      "tokens_per_row_mean": round(total / max(1, len(chosen))),
                      "max_row_tokens": max((r["tokens"] for r in chosen), default=0),
                      "optimizer_steps": -(-sum(r.get("sequences", 1) for r in chosen) * a.copies // 32),
                      "left_out": dict(why)}, indent=1)
    print(summary)
    if a.stats:
        Path(a.stats).write_text(summary + "\n")


if __name__ == "__main__":
    main()
