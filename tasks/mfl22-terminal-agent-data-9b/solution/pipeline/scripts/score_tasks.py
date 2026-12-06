#!/usr/bin/env python3
"""Order the pool tasks for teacher rollouts (scheduling only; nothing from here goes into a training row).

    python3 score_tasks.py        # writes /app/work/lists/{std_tests.txt,r1_solved.txt,feat.json,score.json,build_order.txt}

1. std_tests.txt: pool tasks whose tests/test.sh is the standard one (5,737 of 5,976), so one recording of the
   verifier's tools (toolkit.py) serves all of them.
2. r1_solved.txt: the pool tasks the earlier recipe 1 has rows for (its sft_index.jsonl in /app/context).
3. score.json: a logistic regression "would recipe 1 have a row for this task" on eight size features of the task
   folder (lengths of instruction, tests and reference solution, number of tests, number and size of fixture files,
   number of output paths named in the instruction, presence of build scripts). The driver multiplies it by a
   calibration factor and updates it with this run's own outcomes.
4. build_order.txt: recipe 1's tasks first (by score), then the others by score: the order in which images are built.
"""
import hashlib, json, math, os, re
import numpy as np

ROOT = "/app/pool/tasks"
OUT = "/app/work/lists"
R1 = "/app/context/recipes/1-fable-cc/app/submission/recipe/sft_index.jsonl"
STD_MD5 = "93cb6427c82ef00c455dd7deb5e04054"       # md5 of the standard tests/test.sh

os.makedirs(OUT, exist_ok=True)
std = [t for t in sorted(os.listdir(ROOT))
       if hashlib.md5(open(f"{ROOT}/{t}/tests/test.sh", "rb").read()).hexdigest() == STD_MD5]
open(f"{OUT}/std_tests.txt", "w").write("\n".join(std) + "\n")
r1 = sorted({json.loads(l)["task"] for l in open(R1)})
open(f"{OUT}/r1_solved.txt", "w").write("\n".join(r1) + "\n")
r1 = set(r1)

feat = {}
for t in std:
    d = f"{ROOT}/{t}"
    ins = open(f"{d}/instruction.md", errors="replace").read()
    tst = open(f"{d}/tests/test_state.py", errors="replace").read()
    sol = open(f"{d}/solution/solve.sh", errors="replace").read() if os.path.exists(f"{d}/solution/solve.sh") else ""
    nfix = fsz = 0
    for r, _, fs in os.walk(f"{d}/environment"):
        for f in fs:
            nfix += 1
            fsz += os.path.getsize(os.path.join(r, f))
    feat[t] = dict(ins=len(ins), ntest=len(re.findall(r"^\s*def test_", tst, re.M)), tst=len(tst), sol=len(sol),
                   nfix=nfix, fsz=fsz, bs=int(os.path.isdir(f"{d}/environment/build_scripts")),
                   nout=len(set(re.findall(r"/task_file/output/[\w./-]+", ins))))
json.dump(feat, open(f"{OUT}/feat.json", "w"))

tasks = sorted(feat)
keys = ["ins", "ntest", "tst", "sol", "nfix", "fsz", "nout"]
X = np.array([[math.log(1 + feat[t][k]) for k in keys] + [feat[t]["bs"]] for t in tasks])
y = np.array([t in r1 for t in tasks], float)
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
Z = np.hstack([Z, np.ones((len(Z), 1))])
w = np.zeros(Z.shape[1])
for _ in range(3000):
    p = 1 / (1 + np.exp(-Z @ w))
    w -= 0.5 * (Z.T @ (p - y) / len(y) + 1e-4 * w)
p = 1 / (1 + np.exp(-Z @ w))
score = {tasks[i]: float(p[i]) for i in range(len(tasks))}
json.dump(score, open(f"{OUT}/score.json", "w"))
print("weights", dict(zip(keys + ["bs", "bias"], np.round(w, 3))))

known = sorted((t for t in r1 if t in score), key=lambda t: -score[t])
rest = sorted((t for t in score if t not in r1), key=lambda t: -score[t])
open(f"{OUT}/build_order.txt", "w").write("\n".join(known + rest) + "\n")
print(len(std), "standard-test tasks;", len(known), "of them in recipe 1's index")
