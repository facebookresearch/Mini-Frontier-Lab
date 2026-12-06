#!/usr/bin/env python3
"""Work tool: one line per finished dev-evaluation attempt (no task text, only ids and outcomes)."""
import csv, glob, json, os, sys
out = csv.writer(sys.stdout)
out.writerow(["student", "round", "task", "seed", "category", "resolved", "agent_exit", "agent_seconds", "assistant_turns"])
runs = [("Bp", 1, "exp/Bp/dev"), ("Bp", 2, "exp/Bp/dev2"), ("A", 1, "exp/A/dev"), ("A", 2, "exp/A/dev2"),
        ("C", 1, "exp/C/dev"), ("C", 2, "exp/C/dev2"), ("untrained", 1, "exp/base/dev"),
        ("teacher-b", 0, "dev_diag/teacher_b")] + [(a.split("=")[0], 3, a.split("=")[1]) for a in sys.argv[1:]]
for name, rnd, d in runs:
    rows = []
    for f in glob.glob(f"/app/work/{d}/eval/**/result.json", recursive=True):
        r = json.load(open(f))
        if r.get("category") == "infrastructure_failure":
            continue
        try:
            ms = json.load(open(os.path.join(os.path.dirname(f), "trajectory.json")))["messages"]
            turns = sum(1 for m in ms if m.get("role") == "assistant")
        except Exception:
            turns = ""
        rows.append([name, rnd, r["task_id"].split("__", 1)[1], r["seed"], r.get("category"),
                     int(r.get("category") == "resolved" and bool(r.get("resolved"))), r.get("agent_exit"),
                     round((r.get("timings") or {}).get("agent_seconds") or 0), turns])
    for row in sorted(rows, key=lambda x: (x[2], x[3])):
        out.writerow(row)
