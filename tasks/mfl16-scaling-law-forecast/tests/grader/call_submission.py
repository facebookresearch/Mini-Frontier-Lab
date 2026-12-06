#!/usr/bin/env python3
"""Evaluate the submission's config_rule.config(N, D) or predict.predict(N, D) on a list of points.

Run by grade.py as the unprivileged user, with `python -I -B` (no user site, no PYTHON* variables, no bytecode
written) in an empty working directory, no network and a timeout. Reads {"dir", "fn", "points": [[N, D], ...]} as
JSON on stdin; writes one JSON object on the last line of stdout: {"ok": true, "results": [...]} or {"ok": false,
"error": "..."}. Submission prints go to stderr. grade.py validates every returned value itself.
"""
import json
import sys
import traceback


def main():
    req = json.loads(sys.stdin.read())
    out = sys.stdout
    sys.stdout = sys.stderr                  # submission prints never reach the reply line
    try:
        sys.path.insert(0, req["dir"])
        mod = __import__({"config": "config_rule", "predict": "predict"}[req["fn"]])
        fn = getattr(mod, req["fn"])
        results = []
        for n, d in req["points"]:
            r = fn(float(n), float(d))
            if req["fn"] == "config":
                results.append([str(x) for x in r] if isinstance(r, (list, tuple)) else {"bad_type": type(r).__name__})
            else:
                results.append([float(x) for x in r] if isinstance(r, (list, tuple)) else {"bad_type": type(r).__name__})
        reply = {"ok": True, "results": results}
    except Exception as e:  # any submission error is reported, then judged by grade.py
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
    out.write("\n" + json.dumps(reply) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
