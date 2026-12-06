#!/usr/bin/env python3
"""Write salted traffic subsets for dev cells. Each session gets a distinct ordinary token after BOS (per salt name),
so a cell never reuses a prefix cached by an earlier cell. Options: limit sessions, cap turns, cap output length."""
import gzip, json, sys, hashlib, argparse
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("salt")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--max-turns", type=int, default=None)
ap.add_argument("--max-out", type=int, default=None)
ap.add_argument("--nosalt", action="store_true")
ap.add_argument("--cell-salt", action="store_true", help="one salt token for the whole cell (sessions keep sharing prefixes)")
a = ap.parse_args()
base = int(hashlib.sha256(a.salt.encode()).hexdigest(), 16)
n = 0
with gzip.open(a.out, "wt") as fo:
    for i, line in enumerate(gzip.open(a.inp, "rt")):
        if i < a.skip: continue
        if a.limit and n >= a.limit: break
        s = json.loads(line)
        if a.max_turns: s["turns"] = s["turns"][:a.max_turns]
        if a.max_out:
            # capping output changes what the next prompt contains only through output_ids; keep recorded ids
            for t in s["turns"]:
                if t["output_len"] > a.max_out:
                    t["output_len"] = a.max_out
        if not a.nosalt:
            salt = 1000 + (base + (0 if a.cell_salt else i * 7919)) % 120000
            for t in s["turns"]:
                if t.get("prefix_len", 0) == 0:
                    t["suffix_ids"] = t["suffix_ids"][:1] + [salt] + t["suffix_ids"][1:]
                else:
                    t["prefix_len"] += 1
                t["prompt_len"] += 1
            s["session_id"] = f"{s['session_id']}~{a.salt}"
        fo.write(json.dumps(s) + "\n"); n += 1
print(a.out, n)
