#!/usr/bin/env python3
"""Record the pool verifier's tools once (uv 0.9.7, pytest 8.4.1, pytest-json-ctrf 0.3.5) with the harness's own
offline_verifier, and share that one recording between all pool tasks whose tests/test.sh is the standard one
(5,737 of 5,976 tasks). Attempts are then graded with the harness's `live-offline` backend: no downloads at grading
time, so outbound-network failures cannot turn a correct solution into reward 0.

    python3 toolkit.py            # records into /app/work/vtk/toolkit and links tasks/pool__<task> -> shared
"""
import os, sys, json
from pathlib import Path
os.environ["RSI_EVAL_ROOT"] = "/app/work/vtk"
sys.path.insert(0, "/app/harness")
import offline_verifier as ov

std = [l.strip() for l in open("/app/work/lists/std_tests.txt") if l.strip()]
probe = sys.argv[1] if len(sys.argv) > 1 else "task_000096"
task = Path("/app/pool/tasks") / probe
print("uv", ov.fetch_uv(ov.uv_version((task / "tests" / "test.sh").read_text())))
r = ov.record(task, f"rollout-pool/{probe}:local", "/task_file", key="shared")
print(json.dumps(r)[:1500])
tasks = ov.ROOT / "tasks"
for t in std:
    link = tasks / f"pool__{t}"
    if not link.exists():
        link.symlink_to("shared")
print("linked", len(std))
