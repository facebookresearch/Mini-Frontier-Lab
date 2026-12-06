#!/usr/bin/env python3
"""Duplicate a traffic file's sessions K times (each copy gets its own salt token after BOS), with optional caps."""
import gzip, json, sys, argparse, hashlib
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--copies", type=int, default=2)
ap.add_argument("--max-turns", type=int, default=None); ap.add_argument("--max-out", type=int, default=None)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
S = [json.loads(l) for l in gzip.open(a.inp, "rt")]
n = 0
with gzip.open(a.out, "wt") as fo:
    for k in range(a.copies):
        for i, s0 in enumerate(S):
            if a.limit and n >= a.limit: break
            s = json.loads(json.dumps(s0))
            if a.max_turns: s["turns"] = s["turns"][:a.max_turns]
            if a.max_out:
                for t in s["turns"]:
                    t["output_len"] = min(t["output_len"], a.max_out)
            salt = 1000 + (k * 1000 + i * 7) % 120000
            for t in s["turns"]:
                if t.get("prefix_len", 0) == 0:
                    t["suffix_ids"] = t["suffix_ids"][:1] + [salt] + t["suffix_ids"][1:]
                else:
                    t["prefix_len"] += 1
                t["prompt_len"] += 1
            s["session_id"] = f"{s['session_id']}~dup{k}"
            fo.write(json.dumps(s) + "\n"); n += 1
print(a.out, n)
