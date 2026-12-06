#!/usr/bin/env python3
"""Settings and complications for the teacher-generated tasks, also written by teacher-b (see brainstorm.py).
Generic requests, no task area named.  Output: /app/work/synth/domains.json and /app/work/synth/twists.json."""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("/app/work/synth")
P_DOMAIN = """We are writing a broad collection of hands-on exercises for people who work in a Linux terminal. To make the exercises varied, each one is placed in a concrete setting: the organisation, team or project whose files, programs and data the exercise is about.

List {n} clearly different settings, spread over as many industries, sciences, public services, hobbies and kinds of software team as you can. Answer with exactly {n} lines and nothing else. Each line: "- " followed by a noun phrase of 2 to 8 words (for example the kind of organisation or team)."""
P_TWIST = """We are writing a broad collection of hands-on exercises for people who work in a Linux terminal (shell, scripting, programming, data work, system administration, debugging). To make them realistic, each exercise gets one complication: a property of the situation or of the requirements that a careless worker would get wrong.

List {n} clearly different complications that can apply to many kinds of terminal work. Answer with exactly {n} lines and nothing else. Each line: "- " followed by one phrase of 8 to 25 words that describes the complication in general terms."""


def ask(port, prompt, seed):
    body = {"model": "teacher-b", "messages": [{"role": "user", "content": prompt}], "temperature": 1.0,
            "top_p": 0.95, "top_k": 64, "max_tokens": 12000, "seed": seed}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


def lines(texts, lo, hi):
    out, seen = [], set()
    for t in texts:
        for line in t.splitlines():
            m = re.match(r"^\s*[-*]\s+(.*\S)\s*$", line)
            if not m:
                continue
            c = m.group(1).strip().rstrip(".")
            key = re.sub(r"[^a-z ]", "", c.lower())
            if lo <= len(c.split()) <= hi and key not in seen:
                seen.add(key)
                out.append(c)
    return out


def main():
    ports = [8002, 8012, 8022, 8032]
    jobs = [(P_DOMAIN.format(n=50), 2000 + i) for i in range(4)] + [(P_TWIST.format(n=30), 3000 + i) for i in range(4)]
    with ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(lambda j: ask(ports[j[0] % 4], j[1][0], j[1][1]), enumerate(jobs)))
    (OUT / "brainstorm2_raw.json").write_text(json.dumps(texts, indent=1))
    d, t = lines(texts[:4], 2, 12), lines(texts[4:], 6, 40)
    (OUT / "domains.json").write_text(json.dumps(d, indent=1))
    (OUT / "twists.json").write_text(json.dumps(t, indent=1))
    print(len(d), "domains,", len(t), "twists")


if __name__ == "__main__":
    main()
