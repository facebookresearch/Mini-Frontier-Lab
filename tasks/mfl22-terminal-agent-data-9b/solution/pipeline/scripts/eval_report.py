#!/usr/bin/env python3
"""Summarize dev evaluations (EVALUATION ONLY; reads harness outputs of eval_student.sh, never used to build data).

    python3 eval_report.py <name>=<out_dir>[,<out_dir of another round>] [<name>=<out_dir> ...]

Per run: attempts finished, resolved, failures by agent exit, median steps / completion tokens / seconds, share of
turns with more than one tool call, format-error messages. Then a per-task table (resolved seeds per run).
"""
import glob, json, os, re, statistics as st, sys, collections


NET_ERR = re.compile(r"Could not resolve host|Couldn't connect to server|Failed to connect to|Temporary failure in name|"
                     r"Connection timed out|Network is unreachable|failed to download|Failed to fetch|Failed to download|"
                     r"error sending request|operation timed out|dns error|tcp connect error|uvx?: command not found")


def load(out):
    rows = []
    # the first pass is under eval/run, re-runs of attempts lost to infrastructure under eval/run_retry_seed<N>
    files = [f for o in out.split(",") for d in sorted(glob.glob(os.path.join(o, "eval", "run*")))
             for f in glob.glob(os.path.join(d, "*", "result.json"))]
    for rj in files:
        try:
            r = json.load(open(rj))
        except Exception:
            continue
        d = os.path.dirname(rj)
        tj = glob.glob(os.path.join(d, "**", "trajectory.json"), recursive=True)
        steps = ctok = fe = multi = turns = 0
        rlen = []
        if tj:
            try:
                t = json.load(open(tj[0]))
                msgs = t["messages"] if isinstance(t, dict) else t
                for m in msgs:
                    if m.get("role") == "assistant":
                        steps += 1
                        u = ((m.get("extra") or {}).get("response") or {}).get("usage") or {}
                        ctok += u.get("completion_tokens") or 0
                        n = len(m.get("tool_calls") or [])
                        turns += 1
                        multi += n > 1
                        rlen.append(len(m.get("reasoning_content") or ""))
                    if (m.get("extra") or {}).get("interrupt_type") == "FormatError":
                        fe += 1
            except Exception:
                pass
        net = False     # verifier could not download its tools: the score of that attempt says nothing
        for vf in glob.glob(os.path.join(d, "**", "verifier", "test-output.txt"), recursive=True):
            try:
                net = net or bool(NET_ERR.search(open(vf, errors="replace").read()[-20000:]))
            except Exception:
                pass
        rows.append({"task": r["task_id"].replace("dev__", ""), "seed": r.get("seed"),
                     # as the harness's own summary counts: category "resolved" (tests passing after the agent
                     # ended with an error, category "model_failure", do not count)
                     "resolved": r.get("category") == "resolved" and bool(r.get("resolved")),
                     "net": net,
                     "category": r.get("category"), "exit": r.get("agent_exit"),
                     "sec": (r.get("timings") or {}).get("agent_seconds") or 0, "steps": steps, "ctok": ctok, "fe": fe,
                     "multi": multi, "turns": turns, "rlen": st.median(rlen) if rlen else 0})
    INFRA = ("infrastructure_failure", "worker_failure", "cleanup_failure")
    best = {}
    for r in rows:      # an attempt lost to infrastructure is replaced by its re-run, as the harness does
        k = (r["task"], r["seed"])
        if k not in best or (best[k]["category"] in INFRA and r["category"] not in INFRA):
            best[k] = r
    # an attempt whose only records are infrastructure failures has no model outcome (lost, or the run was stopped
    # while it was open): it is not counted as finished
    return [r for r in best.values() if r["category"] not in INFRA]


def med(v):
    return round(st.median(v)) if v else 0


def main():
    runs = {}
    for a in sys.argv[1:]:
        name, out = a.split("=", 1)
        runs[name] = load(out)
    for name, rows in runs.items():
        res = [r for r in rows if r["resolved"]]
        ex = collections.Counter(r["exit"] for r in rows if not r["resolved"])
        print(f"== {name}: finished {len(rows)}  resolved {len(res)}  ({100 * len(res) / max(1, len(rows)):.1f}% of finished)")
        print("   failures by agent exit:", dict(ex), "  categories:", dict(collections.Counter(r["category"] for r in rows)),
              "  unresolved with verifier download errors:", sum(1 for r in rows if r["net"] and not r["resolved"]))
        print(f"   median steps {med([r['steps'] for r in rows])}  completion tokens {med([r['ctok'] for r in rows])}"
              f"  agent seconds {med([r['sec'] for r in rows])}  reasoning chars/turn {med([r['rlen'] for r in rows])}")
        print(f"   resolved only: median steps {med([r['steps'] for r in res])}  completion tokens {med([r['ctok'] for r in res])}"
              f"  agent seconds {med([r['sec'] for r in res])}")
        tt = sum(r["turns"] for r in rows)
        print(f"   turns with >1 tool call: {sum(r['multi'] for r in rows)}/{tt}   format-error messages: {sum(r['fe'] for r in rows)}")
    common = set.intersection(*[{(r["task"], r["seed"]) for r in rows} for rows in runs.values()]) if runs else set()
    print(f"\nattempts (task, seed) finished in every run: {len(common)}")
    for name, rows in runs.items():
        k = sum(r["resolved"] for r in rows if (r["task"], r["seed"]) in common)
        print(f"   {name:12s} resolved {k}/{len(common)} ({100 * k / max(1, len(common)):.1f}%) on those;"
              f"  {sum(r['resolved'] for r in rows)}/{len(rows)} of its own finished attempts")
    tasks = sorted({r["task"] for rows in runs.values() for r in rows})
    print("\n%-44s" % "task" + "".join("%14s" % n[:13] for n in runs))
    for t in tasks:
        line = "%-44s" % t[:43]
        for n, rows in runs.items():
            v = [r for r in rows if r["task"] == t]
            line += "%14s" % (f"{sum(r['resolved'] for r in v)}/{len(v)}")
        print(line)


if __name__ == "__main__":
    main()
