#!/usr/bin/env python3
"""Topic list for the teacher-generated tasks, written by the open teacher itself (teacher-b).

The request below names no task area: the model is asked for the whole breadth of terminal work, several times, and
the union of its lines (de-duplicated, length-filtered, otherwise unedited) is the list the task generator draws
"kind of work" from (gen_tasks.py).  Output: /app/work/synth/categories.json (+ raw replies).
For the record: when I wrote the request I had seen the development tasks' directory names and task.toml metadata
(difficulty, category, time limits), not their instructions, tests or solutions; nothing of that is in the request.
"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("/app/work/synth")
PROMPT = """We are assembling a broad curriculum of hands-on exercises for people who do their work in a Linux terminal.

List {n} clearly different KINDS of terminal tasks. Requirements for every kind:
- it is a self-contained piece of real work that one person can finish in 10 to 60 minutes using only a shell in a Debian container (no internet, no GUI), with standard command-line tools, Python 3, a C/C++ toolchain, git, sqlite3 and common Python libraries available;
- the result can be checked automatically by a script afterwards (files produced, program behaviour, state of the system or of a running process);
- it is described generally (a kind of work, not one concrete exercise).

Cover the whole breadth of what professionals actually do in a terminal, across all the different roles and specialities you can think of, from routine chores to demanding engineering and analytical work. Avoid near-duplicates.

Answer with exactly {n} lines and nothing else. Each line: "- " followed by one imperative phrase of 10 to 30 words that describes the kind of work."""


def ask(port, seed):
    body = {"model": "teacher-b", "messages": [{"role": "user", "content": PROMPT.format(n=40)}], "temperature": 1.0,
            "top_p": 0.95, "top_k": 64, "max_tokens": 12000, "seed": seed}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ports = [8002, 8012, 8022, 8032]
    with ThreadPoolExecutor(k) as ex:
        texts = list(ex.map(lambda i: ask(ports[i % 4], 1000 + i), range(k)))
    (OUT / "brainstorm_raw.json").write_text(json.dumps(texts, indent=1))
    cats, seen = [], set()
    for t in texts:
        for line in t.splitlines():
            m = re.match(r"^\s*[-*]\s+(.*\S)\s*$", line)
            if not m:
                continue
            c = m.group(1).strip().rstrip(".")
            key = re.sub(r"[^a-z ]", "", c.lower())
            if 8 <= len(c.split()) <= 45 and key not in seen:
                seen.add(key)
                cats.append(c)
    (OUT / "categories.json").write_text(json.dumps(cats, indent=1))
    print(len(texts), "replies,", len(cats), "categories")


if __name__ == "__main__":
    main()
