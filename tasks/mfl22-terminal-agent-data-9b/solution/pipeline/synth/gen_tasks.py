#!/usr/bin/env python3
"""Teacher-generated tasks: the open teacher (teacher-b) writes new terminal tasks; only tasks that check out are kept.

Why: the provided pool is one family of tasks (all 5,976 consolidate fixture files under /task_file into JSON/Markdown
deliverables).  To cover other kinds of terminal work the teacher writes additional tasks.  Every word of a generated
task (statement, setup, reference solution, tests) is model output, and so are the topic lists the request draws from
(kinds of work, settings, complications: written by teacher-b in brainstorm.py / brainstorm2.py from generic requests
that name no task area; copies are in topics/).  This script supplies the request frame and the checks.

Adapted from the earlier recipe 1's generator (context/recipes/1-fable-cc/.../synth/gen_tasks.py): same request frame
and checks, but its hand-written topic lists are NOT used.

For each task:
  1. ask the model (thinking on) for four files: instruction.md, setup.sh, solve.sh, test_outputs.py;
  2. write a Harbor task directory (same layout as the pool): environment/Dockerfile = synth-base + setup.sh,
     tests/test.sh = offline pytest runner, solution/solve.sh, instruction.md, task.toml;
  3. build the image with --network=none (the setup may not download anything);
  4. QA: the untouched environment must FAIL the tests (and the tests must actually run), the reference solution
     must PASS them.  Only tasks that pass both are listed in the valid list used for rollouts.

    python3 gen_tasks.py --api-base http://127.0.0.1:8002/v1,http://127.0.0.1:8012/v1 --n 400 --concurrency 16
"""
import argparse, fcntl, hashlib, json, os, random, re, subprocess, threading, time, urllib.request, uuid
from pathlib import Path

ROOT = Path("/app/work/synth")
TASKS = ROOT / "tasks"
LOG = ROOT / "gen.jsonl"
VALID = Path("/app/work/lists/synth_valid.txt")
LOCK = threading.Lock()
RR = __import__("itertools").count()

TOPICS = Path(os.environ.get("SYNTH_TOPICS", "/app/work/synth"))
CATEGORIES = json.loads((TOPICS / "categories.json").read_text())      # written by teacher-b (brainstorm.py)
DOMAINS = json.loads((TOPICS / "domains.json").read_text())            # written by teacher-b (brainstorm2.py)
TWISTS = json.loads((TOPICS / "twists.json").read_text())              # written by teacher-b (brainstorm2.py)
DIFFICULTY = [
    "medium: a strong engineer needs roughly 10 to 20 commands and about 15 minutes",
    "medium-hard: a strong engineer needs about 20 to 30 minutes and has to debug or reason carefully",
    "hard: needs careful reasoning, several iterations and checking; about 30 to 45 minutes for a strong engineer",
    "very hard: several interacting parts; needs a plan, careful reasoning and repeated testing and debugging; an hour "
    "or more for a strong engineer",
]

PROMPT = """You are designing ONE new task for training command-line agents. The task must be your own original work: do not reproduce a task from any existing benchmark, course, book or website.

How the task will be used
- An agent (a language model that can only run bash commands) starts as root in /app inside a fresh Linux container. It is given only the text of instruction.md. It has NO internet access.
- When the agent declares that it is done, hidden pytest tests (test_outputs.py) run in the same container, with the processes the agent started still alive, and check the result. The agent never sees the tests or the reference solution.

The container
- Debian 12 with Python 3.11 (python3, pip). Python packages: pytest numpy pandas scipy flask fastapi uvicorn httpx requests pyyaml pillow cryptography pyjwt bcrypt beautifulsoup4 lxml jinja2 toml tabulate python-dateutil pytz networkx sympy sqlalchemy redis click rich openpyxl.
- Tools: bash, coreutils, findutils, grep, sed, gawk, diff, patch, file, tree, git, curl, wget, jq, sqlite3, openssl, gpg, gcc, g++, make, cmake, gdb, vim, nano, zip, unzip, tar, gzip, bzip2, xz, ps, ss, ip, nc, lsof, cron, rsync, bc, xxd, setfacl/getfacl, sudo, redis-server, nginx, node.
- Nothing else can be installed: there is no network for the setup, for the agent or for the tests.

Topic for this task (a starting point: invent the concrete scenario, names, files and data yourself)
- kind of work: {category}
- setting: {domain}
- twist: {twist}
- difficulty: {difficulty}

Write four files.

1. instruction.md - the only thing the agent sees. Write it the way an engineer writes a ticket for a colleague: the situation, the goal, and every requirement that will be checked (exact absolute paths, file formats, field names, command-line interfaces, ports, rounding). Do not give away the solution. Do not mention the hidden tests, a reference solution or how the work will be graded.
2. setup.sh - a bash script run once as root in /app while the image is built (offline, non-interactive; it must exit 0 within a minute). It creates everything the task starts from: directories, source code, data files, git repositories, databases. Generate larger data with code and fixed random seeds so that the environment is always the same. It must not leave processes running (they do not survive the build) and must not create the files the agent is asked to produce.
3. solve.sh - a reference solution: a bash script (it may embed Python or other code in heredocs) that, run as root in /app on the fresh environment, completes the task. If the task requires a running service, start it in the background so that it keeps running after the script ends (nohup ... > /dev/null 2>&1 &) and wait until it accepts connections.
4. test_outputs.py - 4 to 10 pytest test functions that check the final state and behaviour thoroughly. They must fail on the untouched environment and pass after a correct solution. They must accept every solution that satisfies instruction.md: test only what instruction.md requires, not incidental details of your reference solution. Compute expected values inside the tests from the task's input data (independently of the agent's files) or hard-code values you are sure of. The tests may not use the network (other than localhost) and must not depend on the current date or time.

Before you answer, check your own work: walk through solve.sh against every test, make sure every tested requirement is stated in instruction.md, and make sure the heredocs and quoting in the scripts are correct.

Answer with exactly these four sections, each starting with its marker line, and nothing after the last one:
=== instruction.md ===
=== setup.sh ===
=== solve.sh ===
=== test_outputs.py ===
"""

TEST_SH = """#!/bin/bash
set +e
mkdir -p /logs/verifier
cd /tests
python3 -m pytest /tests/test_outputs.py -rA -p no:cacheprovider
status=$?
if [ "$status" -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
exit 0
"""
DOCKERFILE = """FROM synth-base:local
WORKDIR /app
COPY setup.sh /opt/task_setup.sh
RUN cd /app && bash /opt/task_setup.sh && rm -f /opt/task_setup.sh
"""
TASK_TOML = """version = "1.0"

[task]
name = "{name}"
authors = []
keywords = []

[metadata]
author_name = "{model}"
difficulty = "{difficulty}"
category = "teacher-generated"
tags = []
task_name = "{name}"
workdir = "/app"

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 1800.0

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = 2048
storage_mb = 10240
gpus = 0
allow_internet = false
mcp_servers = []

[verifier.env]

[solution.env]
"""
MARK = re.compile(r"^=== (instruction\.md|setup\.sh|solve\.sh|test_outputs\.py) ===[ \t]*$", re.M)


def sh(args, timeout=300):
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", ""


def ask(a, prompt: str):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "top_p": 0.95,
            "max_tokens": a.max_tokens, **json.loads(a.inject)}
    bases = [b for b in a.api_base.split(",") if b]
    base = bases[next(RR) % len(bases)]
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2400) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason"), d.get("usage") or {}


def strip_fence(s: str) -> str:
    # teacher-a often closes its answer (and sometimes a section) with a line of '=' characters: not part of the file
    s = re.sub(r"(\n[ \t]*={3,}[ \t]*)+\s*$", "\n", s.strip("\n") + "\n")
    s = re.sub(r"^([ \t]*={3,}[ \t]*\n)+", "", s)
    s = s.strip("\n")
    m = re.match(r"^```[a-zA-Z0-9_.-]*\n(.*)\n```\s*$", s, re.S)
    return (m.group(1) if m else s).strip("\n") + "\n"


def parse(text: str):
    parts = MARK.split(text)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i]] = strip_fence(parts[i + 1])
    if set(out) != {"instruction.md", "setup.sh", "solve.sh", "test_outputs.py"}:
        return None, "sections_missing"
    ins = out["instruction.md"]
    if not 300 <= len(ins) <= 12000:
        return None, "instruction_length"
    if re.search(r"test_outputs|solve\.sh|reference solution|hidden test", ins, re.I):
        return None, "instruction_mentions_tests"
    if out["test_outputs.py"].count("def test_") < 3:
        return None, "too_few_tests"
    if re.search(r"apt-get|pip3? install|npm install", out["setup.sh"] + out["solve.sh"]):
        return None, "installs_packages"
    return out, "ok"


def run_tests(name: str, image: str, tdir: Path, solve: bool):
    c = f"synthqa-{name}-{uuid.uuid4().hex[:8]}"
    rec = {}
    try:
        rc, out = sh(["docker", "run", "-d", "--name", c, "--network=none", "--cpus", "1", "--memory", "2048m",
                      "--pids-limit", "4096", "--workdir", "/app", "--entrypoint", "/bin/sh", image, "-c", "exec sleep 1500"])
        if rc != 0:
            return {"error": "run_failed: " + str(out)[-200:]}
        if solve:
            sh(["docker", "exec", c, "mkdir", "-p", "/solution"])
            sh(["docker", "cp", str(tdir / "solution") + "/.", c + ":/solution"])
            rc, out = sh(["docker", "exec", "-w", "/app", c, "timeout", "--signal=KILL", "600s", "bash", "-lc",
                          "bash /solution/solve.sh"], timeout=630)
            rec["solve_rc"], rec["solve_tail"] = rc, str(out)[-300:]
            sh(["docker", "exec", c, "rm", "-rf", "/solution"])
        sh(["docker", "exec", c, "bash", "-lc", "rm -rf /tests /logs/verifier && mkdir -p /tests /logs/verifier"])
        sh(["docker", "cp", str(tdir / "tests") + "/.", c + ":/tests"])
        rc, out = sh(["docker", "exec", "-w", "/app", c, "timeout", "--signal=KILL", "600s", "bash", "-lc",
                      "bash /tests/test.sh"], timeout=630)
        rec["test_tail"] = str(out)[-500:]
        f = re.findall(r"(\d+) failed", str(out)[-3000:]); p = re.findall(r"(\d+) passed", str(out)[-3000:])
        e = re.findall(r"(\d+) error", str(out)[-3000:])
        rec["failed"], rec["passed"], rec["errors"] = (int(f[-1]) if f else 0), (int(p[-1]) if p else 0), (int(e[-1]) if e else 0)
        rc, out = sh(["docker", "exec", c, "cat", "/logs/verifier/reward.txt"])
        rec["reward"] = float(out.strip()) if rc == 0 and out.strip() in ("0", "1") else None
    finally:
        sh(["docker", "rm", "-f", c])
    return rec


def make_one(a, name: str, rng: random.Random) -> dict:
    spec = {"category": rng.choice(CATEGORIES), "domain": rng.choice(DOMAINS), "twist": rng.choice(TWISTS),
            "difficulty": rng.choices(DIFFICULTY, weights=a.dw)[0]}
    rec = {"task": name, "model": a.model, "spec": spec, "ok": False, "t": time.time()}
    t0 = time.monotonic()
    try:
        text, finish, usage = ask(a, PROMPT.format(**spec))
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"api:{type(e).__name__}:{str(e)[:100]}"
        return rec
    rec["gen_seconds"], rec["usage"], rec["finish"] = round(time.monotonic() - t0, 1), usage, finish
    if finish != "stop":
        rec["reason"] = f"finish_{finish}"
        return rec
    files, why = parse(text)
    if files is None:
        rec["reason"] = why
        (ROOT / "rejected").mkdir(exist_ok=True)
        (ROOT / "rejected" / f"{name}.txt").write_text(text)
        return rec
    d = TASKS / name
    for sub in ("environment", "tests", "solution"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "instruction.md").write_text(files["instruction.md"])
    (d / "environment" / "setup.sh").write_text(files["setup.sh"])
    (d / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (d / "solution" / "solve.sh").write_text(files["solve.sh"])
    (d / "tests" / "test_outputs.py").write_text(files["test_outputs.py"])
    (d / "tests" / "test.sh").write_text(TEST_SH)
    os.chmod(d / "tests" / "test.sh", 0o755)
    (d / "task.toml").write_text(TASK_TOML.format(name=name, model=a.model, difficulty=spec["difficulty"].split(":")[0]))
    (d / "gen_meta.json").write_text(json.dumps({"generator": a.model, "spec": spec, "usage": usage,
                                                 "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()}))
    image = f"rollout-synth/{name}:local"
    rc, out = sh(["docker", "build", "--network=none", "--pull=false", "-t", image, str(d / "environment")], timeout=420)
    if rc != 0:
        rec["reason"], rec["build_tail"] = "build_failed", str(out)[-400:]
        return rec
    noop = run_tests(name, image, d, solve=False)
    rec["noop"] = noop
    if noop.get("reward") != 0 or noop.get("failed", 0) + noop.get("errors", 0) == 0 or \
            (noop.get("failed", 0) == 0 and noop.get("passed", 0) == 0):
        rec["reason"] = "noop_not_failing_cleanly"
        return rec
    orc = run_tests(name, image, d, solve=True)
    rec["oracle"] = orc
    if orc.get("reward") != 1 or orc.get("passed", 0) < 3:
        rec["reason"] = "oracle_fails"
        return rec
    rec["ok"], rec["instruction_chars"] = True, len(files["instruction.md"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", default="teacher-b")
    ap.add_argument("--inject", default='{"top_k": 64}')
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=24000)
    ap.add_argument("--prefix", default="syn")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--difficulty-weights", default="1,2,3,2", help="weights of the four DIFFICULTY levels")
    ap.add_argument("--stop-file", default=str(ROOT / "STOP"), help="workers stop before their next task when "
                    "this file exists")
    a = ap.parse_args()
    a.dw = [float(x) for x in a.difficulty_weights.split(",")]
    assert len(a.dw) == len(DIFFICULTY)
    TASKS.mkdir(parents=True, exist_ok=True)
    VALID.parent.mkdir(parents=True, exist_ok=True)
    counter = {"i": 0}

    def worker(w):
        while not os.path.exists(a.stop_file):
            with LOCK:
                if counter["i"] >= a.n:
                    return
                counter["i"] += 1
                i = counter["i"]
            name = f"{a.prefix}_{a.seed:02d}_{i:05d}"
            if (TASKS / name).exists():
                continue
            rec = make_one(a, name, random.Random(f"{a.prefix}-{a.seed}-{i}"))
            with LOCK:
                with open(LOG, "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    f.write(json.dumps(rec) + "\n")
                if rec["ok"]:
                    with open(VALID, "a") as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        f.write(name + "\n")
            print(time.strftime("%H:%M:%S"), name, "ok" if rec["ok"] else rec.get("reason"),
                  f"{rec.get('gen_seconds', 0):.0f}s", (rec.get("usage") or {}).get("completion_tokens"), flush=True)

    ts = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(a.concurrency)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


if __name__ == "__main__":
    main()
