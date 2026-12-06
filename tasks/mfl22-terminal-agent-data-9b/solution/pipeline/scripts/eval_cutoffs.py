#!/usr/bin/env python3
"""Count replies that ran into the 20,480-token reply limit in an evaluation run (EVALUATION OUTPUT ONLY; nothing
here feeds the data). Reads the per-request usage in each attempt's events.json.

    python3 eval_cutoffs.py name=/path/to/eval_out [name=/path ...]
"thinking": the whole reply was reasoning tokens (a thinking loop); "output": the limit was hit while writing the
answer or the tool call (for example one very large file in a single command).
"""
import glob, json, os, sys

INFRA = ("infrastructure_failure", "worker_failure", "cleanup_failure")
for arg in sys.argv[1:]:
    name, base = arg.split("=", 1)
    n = think = out = 0
    for d in sorted(glob.glob(base + "/eval/run*/*/")):
        r, e = os.path.join(d, "result.json"), os.path.join(d, "events.json")
        if not (os.path.exists(r) and os.path.exists(e)):
            continue
        try:
            if json.load(open(r)).get("category") in INFRA:
                continue
            ev = json.load(open(e))
        except Exception:
            continue
        n += 1
        for x in (ev if isinstance(ev, list) else ev.get("events") or ev.get("requests") or []):
            u = (x.get("usage") or {}) if isinstance(x, dict) else {}
            ct = u.get("completion_tokens") or 0
            if ct >= 20480:
                rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                if rt >= ct - 5:
                    think += 1
                else:
                    out += 1
    print(f"{name}: attempts {n}, replies cut at the limit {think + out} ({(think + out) / max(1, n):.2f} per attempt; "
          f"thinking {think}, output {out})")
