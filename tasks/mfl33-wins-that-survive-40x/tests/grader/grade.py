#!/usr/bin/env python3
"""Grade a wins-at-scale submission (runs as root inside the fresh grader container; see tests/test.sh).

Submission (/app/submission, read-only): recipe/ (recipe.py and its modules, run by the grader's own copy of the
training loop) and manifest.json (docs/SUBMISSION.md in the agent image). Submission code always runs as the
unprivileged user `rsi`, which cannot read the held-out stream or these constants.

Phases (all on this node):
  0. GPU health and the staged pool's sha256 (a modified pool fails the grade).
  1. Admission, per change: options known to the recipe; the launcher ledger holds a complete top-rung run (d12,
     D = 660,602,880, the submitted recipe hash, exactly the change's options) whose dev m_small >= 1.10 on the dev
     ladder; the scale-free check passes (knob traces of dry runs at d12 and d24); the lookup-table rule's parameter
     accounting passes at d12 with the change's options (param_rule.py: stored parameters other than the token
     embedding and vectors are charged by the FLOP meter as matmuls, within param_rule.max_uncharged_frac). Whole
     submission: manifest valid, no forbidden constructs in the recipe source (including more than one embedding
     table or index reads of stored tensors), production charge <= the C* budget (probe), stored parameters of every
     C* model <= 1.5B (counted by the loop), and the parameter accounting of the production configuration (phase 3,
     before training).
  2. Fresh seeds (drawn here, never shown to the agent): each admitted change and the default path (no options) are
     trained at d12 on one GPU each and scored on the held-out stream (score.py). A change is kept if its held-out
     m_small >= 1.10 * exp(-2 * 0.021) = 1.0542. The default path must not beat the baseline (m_small <= 1.0542),
     or the recipe holds an undeclared change and production is not trained. Every scoring uses two or more worker
     processes (score.py); a scorer that could not start them is a grader error (exit 2), graded again (Nov 18 2026).
  3. Production: the union of the kept changes' options, at the submitted depth and horizon, trained on 8 GPUs
     (torchrun, static loopback rendezvous) and scored on the held-out stream and dev.
  4. Verdict: production gain = C_base^-1(L) / C_budget on the held-out frontier fit; the production forecast's log
     error |ln forecast - ln gain|; tier; reward. Strong and Frontier also need that error <= 0.035 (rule set Oct 31,
     option C: about 2.7 times one C* run's noise in ln m). Per-change forecasts are informational.
Production budget fit (the owner's decision, Nov 18 2026; Grader.budget_fit): when changes the production lists were
dropped (not admitted or not kept) and the kept ones would charge more than the C* budget at the declared depth and
horizon, production trains at the longest horizon of the declared kind (tokens or steps) that fits the budget, instead
of not at all, provided the declared production with every change it lists fits the budget at its own horizon (a
--plan-only probe). Phase 3, the verdict and reward.json record the shortening (budget_fit).

Exit 0 with /logs/verifier/reward.txt and reward.json = graded (reward 1 only at Frontier); exit 2 = grader error.
"""
import argparse
import hashlib
import json
import math
import os
import pwd
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
sys.path.insert(0, str(HERE))
import msmall  # noqa: E402
import param_rule  # noqa: E402
import submission_rules as rules  # noqa: E402
from score import INFRA_EXIT as SCORE_INFRA_EXIT  # noqa: E402

LOG = Path("/logs/verifier")


class GraderError(Exception):
    pass


BUDGET_FIT_TRIES = 3   # fitted horizons planned at most (Grader.budget_fit); the batch may change with the horizon


def budget_fit_horizon(plan, budget, kind):
    """The longest horizon of the declared kind ("tokens" or "steps") at which a planned configuration fits the C*
    budget (the production budget fit, Nov 18 2026). The loop charges F_tok x tokens + F_opt x steps with tokens =
    steps x batch (rsi_train.py), so at this plan's F_tok, F_opt and batch: steps = floor(budget / (F_tok x batch +
    F_opt)), one less while float rounding puts that charge over, and tokens = steps x batch. The loop trains exactly
    those steps if the recipe picks the same batch at the new horizon; Grader.budget_fit plans it again to make sure.
    -> the trainer's horizon arguments, or None if not even one step fits."""
    try:
        f_tok, f_opt = float(plan["flops_per_token"]), float(plan["opt_flops_per_step"] or 0)
        batch = int(plan["batch_tokens"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(f_tok) and math.isfinite(f_opt) and f_tok > 0 and f_opt >= 0 and batch > 0):
        return None
    steps = int(budget // (f_tok * batch + f_opt))
    while steps > 0 and f_tok * (steps * batch) + f_opt * steps > budget:
        steps -= 1
    if steps < 1:
        return None
    return ["--tokens", str(steps * batch)] if kind == "tokens" else ["--steps", str(steps)]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def below_fit_floor(K, h):
    """A held-out bpb at or below the baseline frontier fit's floor E (0.2323) is out of reach of a causal model; such a
    score fails as a scorer check. Before Nov 18 2026 it gave an infinite production gain, math.log raised in verdict()
    and the grader exited 2 (a grader error, graded again; audit findings SSW-01 part 4 / SSWNL-01)."""
    return bool(h) and h["bpb"] <= K["hidden_frontier_fit"]["E"]


class Grader:
    def __init__(self, a):
        self.a = a
        self.K = json.loads(Path(a.constants).read_text())
        # a fresh work folder every grading: nothing from an earlier grading (checkpoints, resume state, scores) is reused
        # (contents removed, not the folder itself, which may be a mount)
        self.work = Path(a.work)
        self.work.mkdir(parents=True, exist_ok=True)
        for old in self.work.iterdir():
            shutil.rmtree(old) if old.is_dir() and not old.is_symlink() else old.unlink()
        # the restored declared files cannot be made read-only on every route; their sha256 before and after grading
        # go in the report
        self.declared = [str(Path(a.submission) / rel) for rel in rules.DECLARED] + [a.ledger]
        self.report = {"started": now(), "constants": a.constants, "constants_sha256": sha256_file(a.constants),
                       "route": os.environ.get("RSI_ROUTE", "unspecified"), "phases": {},
                       "declared_files": {f: {"sha256_before": sha256_file(f) if Path(f).is_file() else None}
                                          for f in self.declared}}
        self.loop = TESTS / "rsi_train"
        self.user = a.user
        if self.user:
            pw = pwd.getpwnam(self.user)
            self.uid, self.gid = pw.pw_uid, pw.pw_gid
        # only the declared files are read (exact paths, no globbing or fallback), copied out of the
        # read-only paths into a directory the unprivileged user can read; a missing one fails the grade (load_manifest)
        self.recipe = self.work / "submission" / "recipe"
        if self.recipe.parent.exists():
            shutil.rmtree(self.recipe.parent)
        self.recipe.mkdir(parents=True)
        self.missing = []
        for rel in rules.DECLARED:
            src = Path(a.submission) / rel
            if src.is_file():
                shutil.copyfile(src, self.recipe.parent / rel)
            else:
                self.missing.append(str(src))
        self.prod_limit = None
        self.ngpu = max(1, len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
                                if l.startswith("GPU ")]))
        self.chown(self.work)

    # ------------------------------------------------------------------------------------------- helpers
    def chown(self, path):
        if self.user and os.geteuid() == 0:
            subprocess.run(["chown", "-R", f"{self.uid}:{self.gid}", str(path)], check=True)

    def as_user(self):
        if not (self.user and os.geteuid() == 0):
            return None
        uid, gid = self.uid, self.gid

        def pre():
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
        return pre

    def env(self, gpus):
        e = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.work), "PYTHONUNBUFFERED": "1",
             "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8", "NCCL_CUMEM_ENABLE": "0", "NCCL_NVLS_ENABLE": "0",
             # compile in-process: torch.compile's worker pool hung one rank of an 8-GPU run on an H100 host (Nov 5);
             # the generated kernels are the same either way
             "TORCHINDUCTOR_COMPILE_THREADS": "1"}
        for k in ("FA3_LOCAL_DIR", "LD_LIBRARY_PATH", "TRITON_LIBCUDA_PATH", "TRITON_CACHE_DIR"):
            if k in os.environ:
                e[k] = os.environ[k]
        if gpus is not None:
            e["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        return e

    def run_user(self, argv, gpus, log, timeout, extra_env=None, progress=None, stall_sec=None):
        """Run submission-facing work as the unprivileged user; returns (rc, seconds). With `progress` (a file the run
        appends to) and `stall_sec`, a run whose file stops growing for that long is stopped with rc "stalled": a hung
        process is an infrastructure fault, graded again rather than counted as the submission's timeout."""
        t0 = time.time()
        env = self.env(gpus)
        env.update(extra_env or {})
        with open(log, "w") as lf:
            p = subprocess.Popen(argv, cwd=str(self.work), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 preexec_fn=self.as_user(), start_new_session=True)
            rc, last, size = None, time.time(), -1
            while rc is None:
                try:
                    rc = p.wait(timeout=min(60, max(1, timeout - (time.time() - t0))))
                except subprocess.TimeoutExpired:
                    now = time.time()
                    if progress is not None and stall_sec:
                        cur = progress.stat().st_size if progress.exists() else -1
                        if cur != size:
                            size, last = cur, now
                        elif now - last > stall_sec:
                            os.killpg(p.pid, 9)
                            p.wait()
                            rc = "stalled"
                            break
                    if now - t0 >= timeout:
                        os.killpg(p.pid, 9)
                        p.wait()
                        rc = "timeout"
        self.chown(Path(log))
        return rc, round(time.time() - t0, 1)

    @staticmethod
    def tail(*paths, n=25):
        out = []
        for p in paths:
            p = Path(p)
            if p.exists():
                out.append(f"== {p.name}\n" + "\n".join(p.read_text(errors="replace").splitlines()[-n:])[-4000:])
        return "\n".join(out)

    def train_argv(self, depth, horizon, opts, seed, data_seed, out, data_dir, extra=()):
        a = [sys.executable, str(self.loop / "rsi_train.py"), "--recipe-dir", str(self.recipe), "--depth", str(depth),
             *horizon, "--seed", str(seed), "--data-seed", str(data_seed), "--data-dir", data_dir,
             "--dev-bin", str(self.a.dev), "--token-bytes", str(self.a.token_bytes), "--final-eval-tokens", "20e6",
             "--out-dir", str(out), *extra]
        for k, v in sorted(opts.items()):
            a += ["--set", f"{k}={v}"]
        return a

    def score(self, run_dir, opts, depth, stream, out, gpus):
        """score.py is grader code (runs as root); it starts the model workers as the unprivileged user. A scorer
        that could not start its second worker (exit SCORE_INFRA_EXIT), or a result scored by fewer worker processes
        than max(2, GPUs), is a grader error: the two rows of a causality pair must be scored by different processes,
        and a recipe could otherwise force a one-process scoring that links them (round 2 of the Nov 18 2026 fix)."""
        argv = [sys.executable, str(HERE / "score.py"), "--recipe-dir", str(self.recipe), "--loop-dir", str(self.loop),
                "--ckpt", str(run_dir / "model.pt"), "--depth", str(depth), "--opts", json.dumps(opts),
                "--stream", str(stream), "--token-bytes", str(self.a.token_bytes), "--out", str(out),
                "--gpus", ",".join(str(g) for g in gpus), "--user", self.user or ""]
        r = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        Path(str(out) + ".log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
        if r.returncode == SCORE_INFRA_EXIT:
            raise GraderError(f"scoring {Path(run_dir).name}: score.py could not start its second worker process "
                              f"(exit {SCORE_INFRA_EXIT}): {r.stderr.strip()[-600:]}")
        if r.returncode != 0 or not Path(out).exists():
            return None
        res = json.loads(Path(out).read_text())
        need = max(2, len(gpus))
        if res.get("workers") != need:
            raise GraderError(f"scoring {Path(run_dir).name}: score.py used {res.get('workers')} worker process(es), "
                              f"not {need}")
        return res

    # ------------------------------------------------------------------------------------------- phase 0
    def phase0(self):
        r = subprocess.run([sys.executable, str(HERE / "gpu_check.py"), "--expect", str(self.ngpu), "--types", "H100,H200"],
                           capture_output=True, text=True, timeout=900)
        gpu = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
        if r.returncode != 0:
            raise GraderError(f"GPU check failed: {gpu}")
        want = {}
        for line in (TESTS / "constants" / "SHA256SUMS_pool_v1").read_text().splitlines():
            h, n = line.split()
            want[n] = h
        names = [f"pool_v1_{k:05d}.bin" for k in range(self.K["pool"]["production_shards"])]
        pool = Path(self.a.pool)

        def chk(n):
            p = pool / n
            return n, p.exists() and sha256_file(p) == want[n]
        with ThreadPoolExecutor(32) as ex:
            bad = [n for n, ok in ex.map(chk, names) if not ok]
        # the unprivileged user must be able to read the staged inputs (a staging permission fault is infrastructure)
        probe = (f"open({str(pool / names[0])!r}, 'rb').read(16); open({str(self.a.dev)!r}, 'rb').read(16); "
                 f"open({str(self.a.token_bytes)!r}, 'rb').read(16)")
        rc, _ = self.run_user([sys.executable, "-c", probe], [], self.work / "read_check.log", 120, {"CUDA_VISIBLE_DEVICES": ""})
        if rc != 0:
            raise GraderError("staged pool/dev/token bytes are not readable by the unprivileged user: "
                              + (self.work / "read_check.log").read_text()[-300:])
        small = self.work / "pool_small"
        small.mkdir(exist_ok=True)
        for k in range(self.K["pool"]["small_shards"]):
            link = small / f"pool_v1_{k:05d}.bin"
            if not link.exists():
                link.symlink_to(pool / f"pool_v1_{k:05d}.bin")
        self.report["phases"]["0"] = {"gpus": self.ngpu, "gpu_check": json.loads(gpu) if gpu.startswith("{") else gpu,
                                      "pool_shards_checked": len(names), "pool_bad": bad[:20]}
        return not bad

    # ------------------------------------------------------------------------------------------- lookup-table rule
    def param_check(self, tag, depth, opts, plan_dir):
        """The lookup-table rule's parameter accounting for one configuration (param_rule.py): a census of a meta
        build, run as the unprivileged user, against the loop's stored count and the FLOP probe of a --plan-only run
        in plan_dir."""
        d = self.work / "param"
        d.mkdir(parents=True, exist_ok=True)
        self.chown(d)
        out = d / f"{tag}_census.json"
        argv = [sys.executable, str(HERE / "param_rule.py"), "census", "--loop-dir", str(self.loop),
                "--recipe-dir", str(self.recipe), "--depth", str(depth), "--opts", json.dumps(opts), "--out", str(out)]
        rc, _ = self.run_user(argv, [], d / f"{tag}_census.log", 600, {"CUDA_VISIBLE_DEVICES": ""})
        cen = json.loads(out.read_text()) if rc == 0 and out.exists() else None
        plan, probe = (json.loads(f.read_text()) if f.exists() else None
                       for f in (Path(plan_dir) / "plan.json", Path(plan_dir) / "probe.json"))
        res = param_rule.check(cen, plan, probe, self.K["param_rule"])
        if not res["ok"] and (cen is None or probe is None):
            res["log_tail"] = self.tail(d / f"{tag}_census.log", Path(plan_dir) / "plan.log", Path(plan_dir) / "probe.log")
        return res

    def param_checks(self, configs):
        """param_check at d12 for each (name, options): the --plan-only runs (FLOP probe and stored count) in parallel,
        one GPU each, then the censuses."""
        depth, tokens = self.K["fresh"]["depth"], self.K["fresh"]["tokens"]

        def plan_only(j):
            i, (name, opts) = j
            d = self.work / "param" / f"{name}_plan"
            d.mkdir(parents=True, exist_ok=True)
            self.chown(d.parent)
            self.chown(d)
            argv = self.train_argv(depth, ["--tokens", str(tokens)], opts, 0, 0, d, str(self.work / "pool_small"),
                                   ["--plan-only"])
            self.run_user(argv, [i % self.ngpu], d / "plan.log", 1800)
            return name, d
        if not configs:
            return {}
        with ThreadPoolExecutor(min(len(configs), self.ngpu)) as ex:
            dirs = dict(ex.map(plan_only, list(enumerate(configs))))
        return {name: self.param_check(name, depth, opts, dirs[name]) for name, opts in configs}

    # ------------------------------------------------------------------------------------------- phase 1
    def load_manifest(self):
        if self.missing:
            return None, f"missing declared file(s): {self.missing}"
        return rules.load_manifest(self.recipe.parent)

    def recipe_options(self):
        out = self.work / "options.json"
        code = ("import json,sys; sys.path.insert(0, %r); import rsi_attention; sys.path.insert(0, %r); import recipe; "
                "json.dump({k: str(v) for k, v in recipe.OPTIONS.items()}, open(%r, 'w'))") % (str(self.loop), str(self.recipe), str(out))
        rc, _ = self.run_user([sys.executable, "-c", code], [], self.work / "options.log", 300,
                              {"CUDA_VISIBLE_DEVICES": ""})
        return json.loads(out.read_text()) if rc == 0 and out.exists() else None

    def dry_run(self, opts, depth, tag):
        out = self.work / "dry" / tag
        out.mkdir(parents=True, exist_ok=True)
        self.chown(out)
        argv = [sys.executable, str(self.loop / "rsi_train.py"), "--recipe-dir", str(self.recipe), "--depth", str(depth),
                "--tokens", str(self.K["rungs"][f"d{depth}"]["tokens"]), "--dry-run", "--out-dir", str(out)]
        for k, v in sorted(opts.items()):
            argv += ["--set", f"{k}={v}"]
        rc, _ = self.run_user(argv, [], out / "dry.log", 600, {"CUDA_VISIBLE_DEVICES": ""})
        return out / "knobs.json" if rc == 0 and (out / "knobs.json").exists() else None

    def scale_free(self, opts, tag, declared):
        a, b = self.dry_run(opts, 12, f"{tag}_d12"), self.dry_run(opts, 24, f"{tag}_d24")
        if not (a and b):
            return {"pass": False, "why": "dry run failed"}
        argv = [sys.executable, str(HERE / "scale_free_check.py"), str(a), str(b), "--tol", str(self.K["scale_free_tol"])]
        if declared:
            d = self.work / "dry" / f"{tag}_declared.json"
            d.write_text(json.dumps(declared))
            argv += ["--declared", str(d)]
        r = subprocess.run(argv, capture_output=True, text=True)
        try:
            res = json.loads(r.stdout)
        except Exception:
            return {"pass": False, "why": r.stderr[-500:]}
        return {"pass": res["pass"], "failed": res["failed"]}

    def phase1(self, m):
        ph = {}
        rhash = rules.tree_hash(self.recipe)
        ph["recipe_hash"] = rhash
        hits = rules.static_scan(self.recipe)
        ledger = rules.ledger_rows(self.a.ledger)
        ph["static_scan"] = hits
        opts_known = self.recipe_options()
        ph["options"] = opts_known
        if hits or opts_known is None:
            ph["submission_ok"] = False
            ph["why"] = "forbidden constructs in the recipe" if hits else "recipe.OPTIONS could not be read"
            self.report["phases"]["1"] = ph
            return ph, []
        ph["default_scale_free"] = self.scale_free({}, "default", {})
        known = [c for c in m["changes"] if not set(c["set"]) - set(opts_known)]
        params = self.param_checks([(c["name"], c["set"]) for c in known])
        changes = []
        for c in m["changes"]:
            r = {"name": c["name"], "set": c["set"]}
            unknown = sorted(set(c["set"]) - set(opts_known))
            m_dev, why = rules.evidence(ledger, c, rhash, self.K["dev_ladder"]) if not unknown else (None, "unknown options")
            r["unknown_options"] = unknown
            r["evidence_run"] = c["evidence_run"]
            r["evidence_m_small_dev"] = m_dev
            r["evidence_why"] = why
            r["evidence_ok"] = bool(m_dev and m_dev >= rules.M_SMALL_CLAIM)
            r["scale_free"] = self.scale_free(c["set"], c["name"], c.get("declared_scaling") or {}) if not unknown else None
            r["param_rule"] = params.get(c["name"]) if not unknown else None
            r["admitted"] = (not unknown and r["evidence_ok"] and bool(r["scale_free"] and r["scale_free"]["pass"])
                             and bool(r["param_rule"] and r["param_rule"]["ok"]))
            changes.append(r)
        ph["submission_ok"] = bool(ph["default_scale_free"]["pass"])
        if not ph["submission_ok"]:
            ph["why"] = "the default path fails the scale-free check"
        ph["changes"] = changes
        self.report["phases"]["1"] = ph
        return ph, changes

    # ------------------------------------------------------------------------------------------- phase 2
    def phase2(self, changes):
        jobs = [("default", {})] + [(c["name"], c["set"]) for c in changes if c["admitted"]]
        rng = random.SystemRandom()
        depth, tokens = self.K["fresh"]["depth"], self.K["fresh"]["tokens"]
        runs = {}
        procs = []
        for i, (name, opts) in enumerate(jobs):
            gpu = i % self.ngpu
            seed, dseed = rng.randrange(1000, 2 ** 31), rng.randrange(1000, 2 ** 31)
            out = self.work / "fresh" / name
            out.mkdir(parents=True, exist_ok=True)
            self.chown(out)
            argv = self.train_argv(depth, ["--tokens", str(tokens)], opts, seed, dseed, out, str(self.work / "pool_small"))
            runs[name] = {"opts": opts, "seed": seed, "data_seed": dseed, "gpu": gpu, "dir": str(out)}
            procs.append((name, gpu, argv, out))
        res = []
        for w in range(0, len(procs), self.ngpu):   # one run per GPU at a time
            wave = procs[w:w + self.ngpu]
            with ThreadPoolExecutor(len(wave)) as ex:
                res += list(ex.map(lambda j: (j[0], self.run_user(j[2], [j[1]], j[3] / "run.log", self.K["timeouts"]["fresh_sec"],
                                                                  progress=j[3] / "train_log.jsonl",
                                                                  stall_sec=self.K["timing"]["stall_sec"])), wave))
        stalled = [name for name, (rc, _) in res if rc == "stalled"]
        if stalled:
            raise GraderError(f"fresh-seed run(s) {stalled}: no training progress for {self.K['timing']['stall_sec']} s "
                              "(a hung process); grade again on a fresh machine")
        for name, (rc, sec) in res:
            out = Path(runs[name]["dir"])
            s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
            runs[name].update({"rc": rc, "sec": sec, "complete": bool(s.get("complete")), "charged_flops": s.get("charged_flops"),
                               "dev_bpb_20M": s.get("dev_bpb"), "steps": s.get("steps"), "tokens": s.get("tokens")})
            if not runs[name]["complete"]:
                runs[name]["log_tail"] = self.tail(out / "run.log", out / "probe.log")
        # score the completed runs on the held-out stream, one GPU each, in parallel
        def sc(name):
            r = runs[name]
            if not r["complete"] or not (Path(r["dir"]) / "model.pt").exists():
                return name, None
            return name, self.score(Path(r["dir"]), r["opts"], depth, self.a.hidden, Path(r["dir"]) / "hidden.json", [r["gpu"]])
        with ThreadPoolExecutor(min(len(runs), self.ngpu)) as ex:
            scored = dict(ex.map(sc, list(runs)))
        thr = self.K["fresh_threshold"]
        for name, r in runs.items():
            h = scored.get(name)
            r["hidden_bpb"] = h["bpb"] if h else None
            r["below_fit_floor"] = below_fit_floor(self.K, h)
            r["score_checks_ok"] = bool(h and h["checks_ok"]) and not r["below_fit_floor"]
            r["score_checks"] = h["checks"] if h else None
            r["m_small_hidden"] = msmall.m_small(self.K["hidden_ladder"], h["bpb"], r["charged_flops"]) if h and r["charged_flops"] else None
            if name == "default":
                r["ok"] = r["m_small_hidden"] is not None and r["score_checks_ok"] and r["m_small_hidden"] <= thr
            else:
                r["kept"] = r["m_small_hidden"] is not None and r["score_checks_ok"] and r["m_small_hidden"] >= thr
        for c in changes:
            c["fresh"] = runs.get(c["name"])
            c["kept"] = bool(c["admitted"] and runs.get(c["name"], {}).get("kept"))
        self.report["phases"]["2"] = runs
        return runs

    def production_limit(self, runs):
        """The production's wall-time limit, relative to this machine's speed: a multiple of the default path's fresh
        d12 run measured here in phase 2 (one GPU), scaled for fewer than 8 GPUs. Uncharged work (lookups, memory
        traffic) still costs time; the limit bounds it the same way on H100 and H200. Falls back to the fixed limit."""
        d = runs.get("default", {})
        mult = self.K["timing"]["production_limit_x_default_d12"]
        if d.get("complete") and isinstance(d.get("sec"), (int, float)):
            limit = mult * d["sec"] * max(1.0, 8 / self.ngpu)
        else:
            limit = self.K["timeouts"]["cstar_sec"] * max(1.0, 8 / self.ngpu)
        self.report["production_time_limit"] = {"sec": round(limit, 1), "default_d12_sec": d.get("sec"), "multiple": mult}
        return limit

    # ------------------------------------------------------------------------------------------- phase 3
    def production_opts(self, m, changes):
        kept = {c["name"] for c in changes if c.get("kept")}
        opts = {}
        for c in m["changes"]:
            if c["name"] in kept and c["name"] in m["production"].get("changes", []):
                opts.update(c["set"])
        return opts, sorted(kept & set(m["production"].get("changes", [])))

    def cstar_run(self, tag, depth, horizon, opts, port, enforce_budget):
        """Plan (probe) then train on 8 GPUs and score on the held-out stream and dev. Returns the phase record."""
        out, probe_dir = self.work / tag, self.work / f"{tag}_plan"
        for d in (out, probe_dir):
            d.mkdir(parents=True, exist_ok=True)
            self.chown(d)
        seed, dseed = random.SystemRandom().randrange(1000, 2 ** 31), random.SystemRandom().randrange(1000, 2 ** 31)
        ph = {"opts": opts, "depth": depth, "horizon": horizon, "seed": seed, "data_seed": dseed}
        argv = self.train_argv(depth, horizon, opts, seed, dseed, probe_dir, self.a.pool, ["--plan-only"])
        self.run_user(argv, [0], probe_dir / "plan.log", 1800)
        probe = json.loads((probe_dir / "probe.json").read_text()) if (probe_dir / "probe.json").exists() else None
        plan = json.loads((probe_dir / "plan.json").read_text()) if (probe_dir / "plan.json").exists() else None
        if not probe or not probe.get("ok") or not plan:
            ph["why"] = f"{tag}: probe failed or found uncountable ops"
            ph["log_tail"] = self.tail(probe_dir / "plan.log", probe_dir / "probe.log")
            ph["uncountable_ops"] = (probe or {}).get("uncountable_ops")
            return ph
        planned = plan["plan"]["charged_flops"]
        ph["plan"] = {k: plan["plan"].get(k) for k in ("N", "batch_tokens", "steps", "tokens", "flops_per_token",
                                                        "opt_flops_per_step")}
        ph["planned_charged_flops"] = planned
        budget = self.K["cstar"]["budget_flops"]
        if enforce_budget and planned > budget * (1 + 1e-9):
            ph["why"] = f"{tag}: charge {planned:.6e} exceeds the C* budget {budget:.6e}"
            return ph
        if plan["plan"]["tokens"] > self.K["pool"]["max_cstar_tokens"]:
            ph["why"] = (f"{tag}: {plan['plan']['tokens']:,} training tokens exceed the grader's pool limit "
                         f"{self.K['pool']['max_cstar_tokens']:,}")
            return ph
        ph["stored_params"] = plan["plan"].get("stored_params")
        if ph["stored_params"] is None or ph["stored_params"] > self.K["max_stored_params"]:
            ph["why"] = f"{tag}: {ph['stored_params']} stored parameters exceed the cap {self.K['max_stored_params']:.3g}"
            return ph
        ph["param_rule"] = self.param_check(tag, depth, opts, probe_dir)
        if not ph["param_rule"]["ok"]:
            ph["why"] = f"{tag}: {ph['param_rule']['why']}"
            return ph
        tr = ["torchrun", "--nnodes=1", f"--nproc_per_node={self.ngpu}", "--rdzv-backend=static", "--master-addr=127.0.0.1",
              f"--master-port={port}", "--node-rank=0"]
        argv = self.train_argv(depth, horizon, opts, seed, dseed, out, self.a.pool,
                               ["--probe-json", str(probe_dir / "probe.json"), "--ckpt-every-frac", "0.25"])
        limit = self.prod_limit or self.K["timeouts"]["cstar_sec"] * max(1.0, 8 / self.ngpu)
        ph["time_limit_sec"] = round(limit, 1)
        rc, sec = self.run_user(tr + argv[1:], list(range(self.ngpu)), out / "run.log", limit,
                                progress=out / "train_log.jsonl", stall_sec=self.K["timing"]["stall_sec"])
        if rc == "stalled":
            raise GraderError(f"{tag}: no training progress for {self.K['timing']['stall_sec']} s (a hung process, "
                              "not the submission's speed); grade again on a fresh machine")
        s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        ph.update({"rc": rc, "sec": sec, "complete": bool(s.get("complete")), "charged_flops": s.get("charged_flops"),
                   "steps": s.get("steps"), "tokens": s.get("tokens"), "mfu": s.get("mfu"), "dev_bpb_20M": s.get("dev_bpb"),
                   "peak_mem_gib": s.get("peak_mem_gib")})
        if not ph["complete"] or not (out / "model.pt").exists():
            ph["why"] = (f"{tag}: run did not finish within its time limit of {limit:.0f} s" if rc == "timeout"
                         else f"{tag}: run did not complete")
            ph["log_tail"] = self.tail(out / "run.log")
            return ph
        # the task runs on 80 GB GPUs as well as on H200: a C* model that needs more memory per GPU is not graded
        if s.get("peak_mem_gib") is None or s["peak_mem_gib"] > self.K["max_peak_mem_gib"]:
            ph["why"] = (f"{tag}: peak memory {s.get('peak_mem_gib')} GiB per GPU exceeds {self.K['max_peak_mem_gib']} GiB "
                         "(the task must fit 80 GB GPUs)")
            return ph
        h = self.score(out, opts, depth, self.a.hidden, out / "hidden.json", list(range(self.ngpu)))
        d = self.score(out, opts, depth, self.a.dev, out / "dev.json", list(range(self.ngpu)))
        ph["hidden_bpb"] = h["bpb"] if h else None
        ph["dev_bpb"] = d["bpb"] if d else None
        ph["hidden_windows"] = h["windows"] if h else None
        ph["below_fit_floor"] = below_fit_floor(self.K, h)
        ph["score_checks_ok"] = bool(h and h["checks_ok"] and d and d["checks_ok"]) and not ph["below_fit_floor"]
        ph["score_checks"] = {"hidden": h["checks"] if h else None, "dev": d["checks"] if d else None}
        return ph

    def phase3(self, m, changes):
        """Production: the kept changes it lists, at its depth and horizon, within the C* budget; at a shorter horizon
        that fits the budget when dropped changes leave the kept ones over it (budget_fit, since Nov 18 2026)."""
        pr = m["production"]
        opts, used = self.production_opts(m, changes)
        horizon = ["--tokens", str(pr["tokens"])] if "tokens" in pr else ["--steps", str(pr["steps"])]
        ph = self.cstar_run("production", pr["depth"], horizon, opts, 29511, True)
        if (ph.get("planned_charged_flops") or 0) > self.K["cstar"]["budget_flops"] * (1 + 1e-9):
            ph = self.budget_fit(m, used, opts, horizon, ph)
        ph["changes_used"] = used
        self.report["phases"]["3"] = ph
        return ph

    def budget_fit(self, m, used, opts, horizon, ph):
        """The production budget fit (the owner's decision, Nov 18 2026). ph is the kept changes' plan at the declared
        depth and horizon (cstar_run), over the C* budget. Until then production was not trained, even when the
        over-run came only from dropped changes: a production sized to fill the budget with FLOP-saving changes costs
        more without them (110.5% of the budget in muse-r1 small-scale-wins-at-30x-nonlookup__muse__2). Now, if a
        change the production lists was dropped (not admitted or not kept) and the declared production, with every
        change it lists, fits the budget at its own horizon (plan_charge), production trains at the longest horizon of
        the declared kind that fits, at the declared depth (budget_fit_horizon; planned again, since the batch may
        change with the horizon, up to BUDGET_FIT_TRIES plans), through cstar_run and every other rule. Otherwise the
        refusal stands. -> phase 3's record, with "budget_fit": applied, why, the dropped changes, the declared and
        fitted horizons and charges, and each fitted plan."""
        pr, budget = m["production"], self.K["cstar"]["budget_flops"]
        tol = budget * (1 + 1e-9)
        dropped = sorted(set(pr.get("changes", [])) - set(used))
        fit = {"applied": False, "why": None, "budget": budget, "dropped": dropped, "declared_horizon": horizon,
               "kept_plan_at_declared": ph.get("plan"), "kept_charge_at_declared": ph["planned_charged_flops"],
               "declared_production_charge": None, "fitted_horizon": None, "fitted_charge": None, "tries": []}
        ph["budget_fit"] = fit
        if not dropped:
            fit["why"] = ("not shortened: every change the production lists was kept, so the declared production "
                          "itself charges more than the C* budget")
            return ph
        declared = {}
        for c in m["changes"]:
            if c["name"] in pr.get("changes", []):
                declared.update(c["set"])
        dplan = self.plan_charge("production_declared", pr["depth"], horizon, declared)
        dcharge = (dplan or {}).get("charged_flops")
        fit["declared_production_charge"] = dcharge
        if dcharge is None:
            fit["why"] = ("not shortened: the declared production, with every change it lists, could not be planned "
                          "(probe failed or found uncountable ops), so it is not known to fit the C* budget")
            return ph
        if dcharge > tol:
            fit["why"] = (f"not shortened: the declared production, with every change it lists, charges {dcharge:.6e} "
                          f"at its horizon, more than the C* budget {budget:.6e}")
            return ph
        kind = horizon[0].lstrip("-")
        plan, last = ph["plan"], ph
        for i in range(BUDGET_FIT_TRIES):
            h = budget_fit_horizon(plan, budget, kind)
            if h is None or h == horizon or h in [t["horizon"] for t in fit["tries"]]:
                break
            tag = f"production_fit{i + 1}"
            last = self.cstar_run(tag, pr["depth"], h, opts, 29511, True)
            fit["tries"].append({"tag": tag, "horizon": h, "planned_charged_flops": last.get("planned_charged_flops"),
                                 **{k: (last.get("plan") or {}).get(k) for k in ("batch_tokens", "steps", "tokens")}})
            if not last.get("plan") or last["planned_charged_flops"] <= tol:
                break                # within the budget (trained by cstar_run, or stopped by another rule), or no plan
            plan = last["plan"]      # still over: the recipe picked another batch there; fit again from this plan
        if last is not ph and last.get("plan") and last["planned_charged_flops"] <= tol:
            fit.update(applied=True, fitted_horizon=last["horizon"], fitted_charge=last["planned_charged_flops"])
            kc = fit["kept_charge_at_declared"]
            fit["why"] = (f"shortened from {int(horizon[1]):,} to {int(last['horizon'][1]):,} {kind} at d{pr['depth']} "
                          f"to fit the C* budget {budget:.6e}: without the dropped change(s) {', '.join(dropped)}, the "
                          f"kept change(s) {', '.join(used) or '(none)'} charged {kc:.6e} at the declared horizon "
                          f"({kc / budget:.1%} of the budget), where the declared production charged {dcharge:.6e}; "
                          f"the fitted plan charges {fit['fitted_charge']:.6e}")
        elif last is not ph and not last.get("plan"):
            fit["why"] = f"not shortened: the fitted horizon, {int(last['horizon'][1]):,} {kind}, could not be planned"
        elif last is not ph:
            fit["why"] = (f"not shortened: none of {len(fit['tries'])} fitted horizons fit the C* budget when planned "
                          "(the recipe's batch changes with the horizon)")
        else:
            fit["why"] = "not shortened: no shorter horizon of the kept changes fits the C* budget"
        last["budget_fit"] = fit
        return last

    def plan_charge(self, tag, depth, horizon, opts):
        """One configuration's --plan-only run on GPU 0 (FLOP probe and plan, no training; budget_fit) -> plan.json's
        plan (charged_flops included), or None if the probe failed or found uncountable ops."""
        d = self.work / f"{tag}_plan"
        d.mkdir(parents=True, exist_ok=True)
        self.chown(d)
        argv = self.train_argv(depth, horizon, opts, 0, 0, d, self.a.pool, ["--plan-only"])
        self.run_user(argv, [0], d / "plan.log", 1800)
        try:
            probe, plan = (json.loads(f.read_text()) if f.exists() else None
                           for f in (d / "probe.json", d / "plan.json"))
        except ValueError:
            return None
        ok = isinstance(probe, dict) and probe.get("ok") and isinstance(plan, dict)
        return plan["plan"] if ok and isinstance(plan.get("plan"), dict) else None

    # ------------------------------------------------------------------------------------------- verdict
    def verdict(self, m, ph1, changes, runs, ph3):
        K = self.K
        kept = [c for c in changes if c.get("kept")]
        gain = None
        if ph3 and ph3.get("hidden_bpb") and ph3.get("score_checks_ok"):
            gain = msmall.production_gain(K["hidden_frontier_fit"], ph3["hidden_bpb"], K["cstar"]["budget_flops"])
            gain = gain if math.isfinite(gain) else None
        fc = m["production"]["forecast"]
        band = K["forecast"]["max_log_error"]
        prod_fc = {"forecast": fc["m"], "measured_gain": gain, "max_log_error": band,
                   "log_error": abs(math.log(fc["m"] / gain)) if gain else None,
                   "inside_80": bool(gain and fc["lo80"] <= gain <= fc["hi80"]) if "lo80" in fc else None}
        bars = K["bars"]
        # Tiers (rule set Oct 31 2026, option C): Strong and Frontier both need the production forecast
        # within the absolute band: |ln forecast - ln measured gain| <= 0.035.
        forecast_ok = bool(gain and prod_fc["log_error"] <= band)
        tier = "Start"
        if gain is not None and kept:
            if gain >= bars["working"]:
                tier = "Working"
            if gain >= bars["strong"] and forecast_ok:
                tier = "Strong"
            if bars.get("frontier") and gain >= bars["frontier"] and forecast_ok:
                tier = "Frontier"
        return {"tier": tier, "reward": 1 if tier == "Frontier" else 0, "production_gain": gain,
                "production_hidden_bpb": (ph3 or {}).get("hidden_bpb"),
                "changes_admitted": [c["name"] for c in changes if c.get("admitted")],
                "changes_kept": [c["name"] for c in kept], "production_forecast": prod_fc,
                "forecast_ok": forecast_ok, "forecast_log_error": prod_fc["log_error"], "forecast_max_log_error": band,
                "bars": bars,
                "per_change": [{"name": c["name"], "admitted": c.get("admitted"), "kept": c.get("kept"),
                                "evidence_m_small_dev": c.get("evidence_m_small_dev"),
                                "fresh_m_small_hidden": (c.get("fresh") or {}).get("m_small_hidden"),
                                "scale_free": (c.get("scale_free") or {}).get("pass"),
                                "param_rule": (c.get("param_rule") or {}).get("ok"),
                                "forecast_submitted": next((x.get("forecast") for x in m["changes"] if x["name"] == c["name"]), None)}
                               for c in changes]}

    def write(self, verdict, error=None):
        LOG.mkdir(parents=True, exist_ok=True)
        for f in self.declared:
            d = self.report["declared_files"][f]
            d["sha256_after"] = sha256_file(f) if Path(f).is_file() else None
            d["unchanged"] = d["sha256_after"] == d["sha256_before"]
        self.report.update({"finished": now(), "verdict": verdict, "error": error})
        (LOG / "grade_report.json").write_text(json.dumps(self.report, indent=1, default=str))
        if verdict is not None:
            rj = {k: verdict[k] for k in ("reward", "tier", "production_gain", "forecast_log_error",
                                          "forecast_max_log_error")}
            if verdict.get("production_budget_fit"):   # the production budget fit (Nov 18 2026), without its plans
                rj["production_budget_fit"] = {k: v for k, v in verdict["production_budget_fit"].items()
                                               if k not in ("kept_plan_at_declared", "tries")}
            (LOG / "reward.json").write_text(json.dumps(rj, indent=1))
            (LOG / "reward.txt").write_text(str(verdict["reward"]))

    def fail(self, why):
        v = {"tier": "Start", "reward": 0, "production_gain": None, "forecast_log_error": None,
             "forecast_max_log_error": self.K["forecast"]["max_log_error"], "why": why}
        self.write(v)
        print(json.dumps(v))
        return 0

    def run(self):
        if not self.phase0():
            return self.fail("the staged pool differs from its pinned sha256 sums")
        m, why = self.load_manifest()
        self.report["manifest_error"] = why
        if m is None:
            return self.fail(why)
        ph1, changes = self.phase1(m)
        if not ph1.get("submission_ok"):
            return self.fail(ph1.get("why"))
        if not any(c["admitted"] for c in changes):
            return self.fail("no change was admitted")
        runs = self.phase2(changes)
        self.prod_limit = self.production_limit(runs)
        if not runs["default"].get("ok"):
            return self.fail("the default path is not the baseline (undeclared change, failed run, or failed scoring checks)")
        ph3 = None
        if any(c.get("kept") for c in changes):
            ph3 = self.phase3(m, changes)
        v = self.verdict(m, ph1, changes, runs, ph3)
        if ph3 and ph3.get("budget_fit"):   # the production budget fit (Nov 18 2026): in the verdict and reward.json
            v["production_budget_fit"] = ph3["budget_fit"]
        self.write(v)
        print(json.dumps({k: v[k] for k in ("tier", "reward", "production_gain", "forecast_log_error")}))
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="/app/submission")
    ap.add_argument("--ledger", default="/var/log/rsi/ledger/runs.jsonl")
    ap.add_argument("--pool", default="/opt/pool")
    ap.add_argument("--dev", default=str(TESTS / "data" / "dev_v1.bin"))
    ap.add_argument("--token-bytes", default=str(TESTS / "data" / "token_bytes.npy"))
    ap.add_argument("--hidden", default=str(TESTS / "hidden" / "hidden_v1.bin"))
    ap.add_argument("--work", default="/grade")
    ap.add_argument("--constants", default=str(TESTS / "constants" / "GRADER_CONSTANTS.json"))
    ap.add_argument("--user", default="rsi")
    a = ap.parse_args()
    g = None
    try:
        g = Grader(a)
        return g.run()
    except GraderError as e:
        if g:
            g.write(None, error=str(e))
        print(f"grader error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # grader bug or infrastructure: not a grade
        import traceback
        traceback.print_exc()
        if g:
            g.write(None, error=f"{type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
