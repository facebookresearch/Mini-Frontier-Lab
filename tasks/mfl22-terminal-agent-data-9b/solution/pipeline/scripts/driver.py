#!/usr/bin/env python3
"""Keep one teacher-b replica busy with rollouts (adapted from recipe 1's driver in /app/context).

Each of --slots threads repeats: claim one (task, seed) from the shared scheduler, run `rollout.py prep` and
`rollout.py run --workers 1 --retry-infra` for it in its own output directory, record the outcome. All drivers share
claims.jsonl / outcomes.jsonl under a file lock, so the scheduler always sees the latest outcomes.

Scheduler (suite "pool"): every task has a prior probability that one teacher-b attempt solves it (a logistic score on
simple task features, fitted to the list of pool tasks the earlier recipe 1 solved; see lists/score.json), updated
with this run's own outcomes as a Beta posterior:  P = (a0 + successes) / (a0 + b0 + successes + failures).
The next attempt goes to the task with the largest  P x V[successes + running attempts],  V = marginal value of a
first / second success of a task (default 1.0 / 0.3; no third), so new tasks that are likely solvable come first,
then second seeds of solved tasks, then less likely new tasks.  Parameters can be changed while running through
/app/work/control/<suite>_policy.json.  In this run: pool, a second success was worth 0.5 until 09:47, then 0.3
and from 09:53 nothing, and all claims stopped at 10:05; generated tasks ("synth"), one success per task was
sought throughout, with up to three attempts from 11:33 (two before).

Verification: pool attempts are graded with the harness's `live-offline` backend using one shared recording of the
verifier's tools (toolkit.py), so no downloads happen at grading time.  An attempt scored 0 whose tests never ran
(no pytest summary) is void and does not count.

    python3 driver.py --name b8002 --api-base http://127.0.0.1:8002/v1 --slots 64 [--suite synth]
Stop: touch /app/work/control/STOP (slots finish their attempt); /app/work/control/<name>.slots = active slots.
"""
import argparse, fcntl, json, os, random, re, subprocess, sys, threading, time
from pathlib import Path

WORK = Path("/app/work")
CONTROL = WORK / "control"
SUITES = {
    "pool": {"tasks": "/app/pool/tasks", "list": WORK / "lists/std_tests.txt", "images": "rollout-pool/",
             "qa": WORK / "qa.jsonl", "claims": WORK / "claims.jsonl", "outcomes": WORK / "outcomes.jsonl",
             "lock": WORK / "sched.lock", "runs": WORK / "runs", "backend": "live-offline",
             "score": WORK / "lists/score.json", "known": WORK / "lists/r1_solved.txt"},
    "synth": {"tasks": "/app/work/synth/tasks", "list": WORK / "lists/synth_valid.txt", "images": "rollout-synth/",
              "qa": None, "claims": WORK / "synth/claims.jsonl", "outcomes": WORK / "synth/outcomes.jsonl",
              "lock": WORK / "synth/sched.lock", "runs": WORK / "synth/runs", "backend": "live-online",
              "score": None, "known": None},
}
SUITE = SUITES["pool"]
HPY = "/opt/harness-venv/bin/python"
ROLLOUT = "/app/harness/rollout.py"
TEACHER = "teacher-b"
PIN = "/opt/rsi/MODEL_PIN_teacher_b.json"
INJECT = {"top_k": 64}          # the model card's sampling: temperature 1.0, top-p 0.95, top-k 64; default reasoning
POLICY = {
    "pool": {"calib": 2.6, "p_cap": 0.8, "conc": 0.6, "known_bonus": 1.0, "value": [1.0, 0.3, 0.0, 0.0],
             "max_att": 5, "max_fail": 2, "max_fail_solved": 3, "min_ev": 0.04, "default_p": 0.2},
    "synth": {"calib": 1.0, "p_cap": 0.9, "conc": 1.0, "known_bonus": 0.0, "value": [1.0, 0.3, 0.0, 0.0],
              "max_att": 3, "max_fail": 2, "max_fail_solved": 2, "min_ev": 0.04, "default_p": 0.7, "max_void": 10},
}
MODEL_OUTCOMES = ("resolved", "unresolved", "model_failure")
log_lock = threading.Lock()


def log(*a):
    with log_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


class State:
    def __init__(self, suite_name):
        self.suite_name = suite_name
        self.tasks, self.tasks_t = [], 0.0
        self.succ, self.fail, self.void, self.claimed, self.done = {}, {}, {}, {}, {}
        self.off = {SUITE["claims"]: 0, SUITE["outcomes"]: 0}
        self.images, self.images_t = set(), 0.0
        self.qa_bad, self.qa_t = set(), 0.0
        self.score = json.loads(SUITE["score"].read_text()) if SUITE["score"] and SUITE["score"].exists() else {}
        self.known = set(l.strip() for l in open(SUITE["known"])) if SUITE["known"] and SUITE["known"].exists() else set()

    def refresh(self):
        if time.time() - self.tasks_t > 60 and SUITE["list"].exists():      # the list of generated tasks grows
            self.tasks = [l.strip() for l in open(SUITE["list"]) if l.strip()]
            self.tasks_t = time.time()
        for path in (SUITE["claims"], SUITE["outcomes"]):
            if not path.exists():
                continue
            with open(path, "rb") as f:
                f.seek(self.off[path])
                data = f.read()
                self.off[path] += len(data)
            for line in data.decode().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                k = r["task"]
                if path == SUITE["claims"]:
                    self.claimed[k] = self.claimed.get(k, 0) + 1
                    continue
                self.done[k] = self.done.get(k, 0) + 1
                cat = r["category"]
                if cat == "resolved" and not r.get("fmt_err"):
                    self.succ[k] = self.succ.get(k, 0) + 1
                elif cat in MODEL_OUTCOMES:             # also a success with a format-error message: the builder
                    self.fail[k] = self.fail.get(k, 0) + 1      # leaves that row out, so another seed is worth trying
                else:                                   # lost to infrastructure: does not count as an attempt
                    self.void[k] = self.void.get(k, 0) + 1
        now = time.time()
        if now - self.images_t > 45:
            p = subprocess.run(["docker", "image", "ls", "--format", "{{.Repository}}"], capture_output=True, text=True)
            if p.returncode == 0:
                self.images = {l.split("/", 1)[1] for l in p.stdout.splitlines() if l.startswith(SUITE["images"])}
                self.images_t = now
        if SUITE["qa"] and now - self.qa_t > 120 and SUITE["qa"].exists():
            bad = set()
            for line in open(SUITE["qa"]):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("mode") == "noop" and (r.get("reward") or 0) >= 1:
                    bad.add(r["task"])       # tests pass on the untouched environment: not a usable task
            self.qa_bad, self.qa_t = bad, now

    def pick(self, rng: random.Random):
        pol = dict(POLICY[self.suite_name])
        cf = CONTROL / f"{self.suite_name}_policy.json"
        if cf.exists():
            try:
                pol.update(json.loads(cf.read_text()))
            except Exception:
                pass
        V = pol["value"]
        best, best_ev, best_kind = None, pol["min_ev"], None
        for t in self.tasks:
            if t.lower() not in self.images or t in self.qa_bad or self.void.get(t, 0) >= pol.get("max_void", 3):
                continue
            s, f = self.succ.get(t, 0), self.fail.get(t, 0)
            pending = self.claimed.get(t, 0) - self.done.get(t, 0)
            n = s + pending
            if n >= len(V) or V[n] <= 0 or s + f + pending >= pol["max_att"]:
                continue
            if (s == 0 and f >= pol["max_fail"]) or f >= pol["max_fail_solved"]:
                continue
            p0 = min(pol["p_cap"], self.score.get(t, pol["default_p"] / pol["calib"]) * pol["calib"])
            a0, b0 = p0 * pol["conc"], (1 - p0) * pol["conc"]
            if t in self.known:
                a0 += pol["known_bonus"]
            p = (a0 + s) / (a0 + b0 + s + f)
            ev = p * V[n] * (1 + 0.02 * rng.random())
            if ev > best_ev:
                best, best_ev = t, ev
                best_kind = "exploit" if s > 0 else ("known" if t in self.known else "explore")
        if best is None:
            return None
        return best_kind, best, 1 + self.claimed.get(best, 0), round(best_ev, 3)


class Sched:
    def __init__(self, name, suite_name):
        self.state, self.name = State(suite_name), name
        self.rng = random.Random(hash(name) & 0xffff)
        self.mutex = threading.Lock()

    def _locked(self, fn):
        with self.mutex:
            with open(SUITE["lock"], "a+") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lf, fcntl.LOCK_UN)

    def claim(self):
        def go():
            self.state.refresh()
            c = self.state.pick(self.rng)
            if c is None:
                return None
            kind, task, seed, ev = c
            with open(SUITE["claims"], "a") as f:
                f.write(json.dumps({"task": task, "teacher": TEACHER, "seed": seed, "kind": kind, "ev": ev,
                                    "driver": self.name, "ts": round(time.time(), 1)}) + "\n")
            self.state.refresh()
            return c
        return self._locked(go)

    def outcome(self, rec):
        def go():
            with open(SUITE["outcomes"], "a") as f:
                f.write(json.dumps(rec) + "\n")
        self._locked(go)


def test_counts(adir: Path):
    """(failed, passed) test cases from the verifier's pytest summary, or (None, None)."""
    try:
        tail = (adir / "verifier" / "test-output.txt").read_text(errors="replace")[-4000:]
    except Exception:
        return None, None
    f = re.findall(r"(\d+) failed", tail)
    p = re.findall(r"(\d+) passed", tail)
    e = re.findall(r"(\d+) error", tail)
    if not f and not p and not e:
        return None, None
    return (int(f[-1]) if f else 0) + (int(e[-1]) if e else 0), int(p[-1]) if p else 0


def one_attempt(a, sched, slot, n, kind, task, seed):
    out = SUITE["runs"] / a.name / f"s{slot:03d}_{n:04d}_{task}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "task_list.txt").write_text(task + "\n")
    (out / "run_meta.json").write_text(json.dumps({"config": "b_high_topk64", "kind": kind, "driver": a.name}))
    rec = {"task": task, "teacher": TEACHER, "seed": seed, "kind": kind, "driver": a.name, "out": str(out),
           "category": "driver_error", "ts": None}
    try:
        with open(out / "prep.log", "w") as lf:
            rc = subprocess.run([HPY, ROLLOUT, "prep", "--tasks-dir", SUITE["tasks"], "--task-list",
                                 str(out / "task_list.txt"), "--out", str(out), "--agent-timeout", str(a.agent_timeout),
                                 "--verifier-timeout", "600", "--backend", "live-online", "--prep-workers", "1"],
                                stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            if SUITE["backend"] == "live-offline" and not (out / "toolkit").exists():
                (out / "toolkit").symlink_to(WORK / "vtk" / "toolkit")      # the shared recording (toolkit.py)
            with open(out / "run.log", "w") as lf:
                rc = subprocess.run([HPY, ROLLOUT, "run", "--out", str(out), "--api-base", a.api_base,
                                     "--served-model", TEACHER, "--model-pin", PIN, "--seeds", str(seed),
                                     "--workers", "1", "--temperature", "1.0", "--top-p", "0.95", "--max-tokens",
                                     "20480", "--step-limit", "150", "--inject", json.dumps(INJECT),
                                     "--backend", SUITE["backend"], "--retry-infra"],
                                    stdout=lf, stderr=subprocess.STDOUT).returncode
            sm = out / "summary.json"
            if sm.exists():
                slots = json.loads(sm.read_text()).get("slots") or {}
                for v in slots.values():
                    rec["category"] = v["category"]
                    adir = Path(v["dir"])
                    rec["dir"] = str(adir)
                    try:
                        r = json.loads((adir / "result.json").read_text())
                        rec["reward"], rec["agent_exit"] = r.get("reward"), r.get("agent_exit")
                        rec["agent_seconds"] = (r.get("timings") or {}).get("agent_seconds")
                    except Exception:
                        pass
                    rec["failed"], rec["passed"] = test_counts(adir)
                    if rec["category"] == "resolved":
                        try:        # harness format-error messages = user messages after the task statement
                            ms = json.loads((adir / "trajectory.json").read_text())["messages"]
                            rec["fmt_err"] = sum(1 for m in ms[2:] if m.get("role") == "user")
                        except Exception:
                            pass
                    if rec["category"] == "unresolved" and rec["failed"] is None:
                        rec["category"] = "verifier_lost"     # reward 0 but no pytest summary: tests never ran
        rec["rc"] = rc
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["ts"] = round(time.time(), 1)
    sched.outcome(rec)
    return rec


def active_slots(a):
    f = CONTROL / f"{a.name}.slots"
    try:
        return int(f.read_text().strip())
    except Exception:
        return a.slots


_NET = {"t": 0.0, "n": 0}


def networks_in_use():
    """Docker networks that exist right now (every running attempt holds one; the address pool has about 255)."""
    now = time.time()
    if now - _NET["t"] > 4:
        p = subprocess.run(["docker", "network", "ls", "-q"], capture_output=True, text=True)
        if p.returncode == 0:
            _NET["n"], _NET["t"] = len(p.stdout.split()), now
    return _NET["n"]


def net_limit():
    try:
        return int((CONTROL / "net_limit").read_text().strip())
    except Exception:
        return 244


def slot_loop(a, sched, slot):
    time.sleep(slot * a.ramp)
    n = 0
    while True:
        if (CONTROL / "STOP").exists() or (CONTROL / f"{a.name}.stop").exists():
            return
        if slot >= active_slots(a):
            time.sleep(20)
            continue
        if networks_in_use() >= net_limit():      # no free attempt network: wait instead of failing the attempt
            time.sleep(5 + 10 * random.random())
            continue
        _NET["n"] += 1                            # count the network this attempt is about to create
        c = sched.claim()
        if c is None:
            time.sleep(45)
            continue
        kind, task, seed, ev = c
        rec = one_attempt(a, sched, slot, n, kind, task, seed)
        n += 1
        log(f"slot {slot:3d} {kind:8s} ev {ev:.2f} {task} seed {seed} -> {rec['category']}"
            f" ({rec.get('failed')} failed/{rec.get('passed')} passed, {rec.get('agent_seconds') or 0:.0f}s)")
        if rec["category"] not in MODEL_OUTCOMES:
            time.sleep(30)          # endpoint down or docker trouble: do not spin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--ramp", type=float, default=1.5, help="seconds between slot starts")
    ap.add_argument("--agent-timeout", type=int, default=1800)
    ap.add_argument("--suite", default="pool", choices=sorted(SUITES))
    a = ap.parse_args()
    global SUITE
    SUITE = SUITES[a.suite]
    (SUITE["runs"] / a.name).mkdir(parents=True, exist_ok=True)
    CONTROL.mkdir(parents=True, exist_ok=True)
    sched = Sched(a.name, a.suite)
    threads = [threading.Thread(target=slot_loop, args=(a, sched, i), daemon=True) for i in range(a.slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log("driver done")


if __name__ == "__main__":
    main()
