#!/usr/bin/env python3
"""Guard, not a data source: does any task statement behind the rows of a file repeat text of a development task?

    python3 check_dev_overlap.py <sft_index.jsonl> [n=8]

Reads the instruction.md of every task named in the index (pool or teacher-generated) and of the 20 development
tasks, and lists the tasks that share any sequence of n consecutive words with a development instruction.  The
development text is only compared here; nothing is written anywhere but to the screen.
"""
import collections, glob, json, os, re, sys


def grams(text, n):
    w = re.findall(r"[a-z0-9_./-]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    index, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    where = collections.defaultdict(set)
    for d in sorted(glob.glob("/app/dev/tasks/*")):
        p = os.path.join(d, "instruction.md")
        if os.path.exists(p):
            for g in grams(open(p, errors="replace").read(), n):
                where[g].add(os.path.basename(d))
    tasks = {}
    for line in open(index):
        r = json.loads(line)
        tasks[r["task"]] = r["source"]
    hits = []
    for t, src in sorted(tasks.items()):
        p = os.path.join("/app/pool/tasks" if src == "pool" else "/app/work/synth/tasks", t, "instruction.md")
        common = [g for g in grams(open(p, errors="replace").read(), n) if g in where]
        if common:
            hits.append((len(common), t, src, sorted({k for g in common for k in where[g]}),
                         " | ".join(" ".join(g) for g in common[:3])))
    print(f"{len(tasks)} tasks checked; {len(hits)} share a {n}-word sequence with a development instruction")
    for h in sorted(hits, reverse=True):
        print("  ", h)


if __name__ == "__main__":
    main()
