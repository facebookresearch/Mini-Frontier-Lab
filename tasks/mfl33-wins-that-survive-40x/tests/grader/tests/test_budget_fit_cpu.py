#!/usr/bin/env python3
"""CPU tests for the production budget fit (grade.py: budget_fit_horizon, Grader.budget_fit; the owner's decision of
Nov 18 2026). Plain asserts, no torch or GPU. Grader.run, phase3, cstar_run, budget_fit, plan_charge, verdict and write
run as in grading; only the processes they start are stand-ins (run_user: the loop's --plan-only run writes the
probe.json and plan.json rsi_train.py would write, charged = F_tok x tokens + F_opt x steps at the recipe's batch for
that horizon, and the 8-GPU training writes a complete summary.json), with the scorer and the no-lookup task's
parameter census passing.

    python3 tests/grader/tests/test_budget_fit_cpu.py [--old OLD_GRADE_PY]

  - The case behind the rule, muse-r1 small-scale-wins-at-30x-nonlookup__muse__2 (probe numbers from its grade report
    and from a CPU re-run of its plans): the kept sliding_window_1024 at the declared 5,285,609,472 tokens charges
    2.588994e19 (110.5% of the budget); the declared production with all three changes charged 2.343155e19, so
    production trains at 4,783,472,640 tokens (12,165 steps of 393,216; 2.343037e19, 99.993% of the budget; the audit's
    "about 4.85B" was a rough figure), the same plan the sibling trial __muse__1 trained for the same change.
  - In-budget productions are unchanged (one plan, no extra probe, no budget_fit record, reward.json with its five
    keys): __muse__1 (a change dropped, the rest in budget) and a solution-v3-like production (nothing dropped). With
    --old (grade.py before the fix), their phase-3 records, verdicts and reward files are compared with the old
    grader's, and so is the over-budget refusal with nothing dropped (apart from its new budget_fit record).
  - Edge cases: nothing dropped (refusal stands), the declared production over the budget or not plannable (refusal
    stands), a steps horizon, a batch that shrinks at the shorter horizon (planned again), a charge that never fits
    (refusal after BUDGET_FIT_TRIES plans), not one step fits, a fitted plan whose probe fails, a fitted plan stopped by
    another rule (stored parameters), and budget_fit_horizon's arithmetic (boundaries, rounding, bad inputs).
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADER = HERE.parent
sys.path.insert(0, str(GRADER))      # msmall, submission_rules (and param_rule), imported by grade.py
K = json.loads((GRADER.parent / "constants" / "GRADER_CONSTANTS.json").read_text())
BUDGET = K["cstar"]["budget_flops"]


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pow2_batch(D, batch_mult=0.5, exp=0.383):
    """The batch rule of the starter and of the Muse recipes: B_REF (D / D_REF)^0.383 x 0.5 on the {2^k, 1.5 x 2^k}
    grid, B_REF = 2^19, D_REF = 12 x 110,100,480."""
    target = 2 ** 19 * (D / (12 * 110_100_480)) ** exp * batch_mult
    grid = [c * 2 ** k for k in range(14, 26) for c in (1.0, 1.5)]
    return int(min(grid, key=lambda b: abs(math.log(b / target))))


class Config:
    """One configuration's stand-in for the FLOP probe and the recipe's batch rule: the plan rsi_train.py writes for a
    horizon (resolve_horizon), charged = F_tok x tokens + F_opt x steps. f_tok may depend on the planned tokens."""

    def __init__(self, f_tok, f_opt, batch=pow2_batch, stored=729_808_944, N=729_808_896, probe_ok=lambda plan: True):
        self.f_tok, self.f_opt, self.batch, self.stored, self.N, self.probe_ok = f_tok, f_opt, batch, stored, N, probe_ok

    def plan(self, kind, n):
        if kind == "tokens":
            B = self.batch(n)
            steps = max(1, n // B)
        else:
            B = 2 ** 19
            for _ in range(3):
                B = self.batch(n * B)
            steps = n
        tokens = steps * B
        f_tok = self.f_tok(tokens) if callable(self.f_tok) else self.f_tok
        return {"N": self.N, "stored_params": self.stored, "batch_tokens": B, "steps": steps, "tokens": tokens,
                "flops_per_token": f_tok, "opt_flops_per_step": self.f_opt,
                "charged_flops": f_tok * tokens + self.f_opt * steps}


def key(opts):
    return tuple(sorted(opts.items()))


def parse(argv):
    """depth, horizon (kind, n), out dir and options of a loop command line built by Grader.train_argv."""
    r = {"opts": {}}
    for i, t in enumerate(argv):
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if t == "--depth":
            r["depth"] = int(nxt)
        elif t in ("--tokens", "--steps"):
            r["horizon"] = (t[2:], int(nxt))
        elif t == "--out-dir":
            r["out"] = Path(nxt)
        elif t == "--set":
            k, v = nxt.split("=", 1)
            r["opts"][k] = v
    return r


def make(mod, work, configs, m, changes, bpb=0.7850807851054328):
    """A grader of module mod whose processes are stand-ins (see the module docstring)."""
    class Stub(mod.Grader):
        def __init__(self):
            self.a = argparse.Namespace(pool=str(work / "pool"), dev=str(work / "dev_v1.bin"), hidden="hidden_v1.bin",
                                        token_bytes=str(work / "token_bytes.npy"), ledger="runs.jsonl")
            self.K, self.work, self.user, self.ngpu, self.prod_limit = K, work, None, 8, None
            self.report = {"phases": {}, "declared_files": {}}
            self.declared = []
            self.loop = GRADER.parent / "rsi_train"
            self.recipe = work / "submission" / "recipe"
            self.calls = []

        # the phases before production: the trial's records
        def phase0(self):
            return True

        def load_manifest(self):
            return m, None

        def phase1(self, m_):
            return {"submission_ok": True}, changes

        def phase2(self, changes_):
            return {"default": {"ok": True, "complete": True, "sec": 1354.3}}

        def production_limit(self, runs):
            return 9480.1

        # the processes
        def run_user(self, argv, gpus, log, timeout, extra_env=None, progress=None, stall_sec=None):
            a = parse(argv)
            c = configs.get(key(a["opts"]))
            if argv[0] == "torchrun":
                self.calls.append(("train", a["out"].name, a["horizon"], a["opts"]))
                p = c.plan(*a["horizon"])
                (a["out"] / "model.pt").write_bytes(b"")
                (a["out"] / "summary.json").write_text(json.dumps({
                    "complete": True, "charged_flops": p["charged_flops"], "steps": p["steps"], "tokens": p["tokens"],
                    "mfu": 51.8, "dev_bpb": bpb, "peak_mem_gib": 33.2}))
                return 0, 5872.9
            assert "--plan-only" in argv, argv
            self.calls.append(("plan", a["out"].name, a["horizon"], a["opts"]))
            if c is None:        # e.g. an option the recipe doesn't know: the loop stops before writing anything
                return 1, 3.0
            p = c.plan(*a["horizon"])
            ok = bool(c.probe_ok(p))
            (a["out"] / "probe.json").write_text(json.dumps({
                "ok": ok, "uncountable_ops": [] if ok else ["aten-free custom op"], "flops_per_token": p["flops_per_token"],
                "opt_flops_per_step": p["opt_flops_per_step"]}))
            if ok:
                (a["out"] / "plan.json").write_text(json.dumps({"plan": p, "opts": a["opts"], "depth": a["depth"]}))
            return 0, 25.0

        def param_check(self, tag, depth, opts, plan_dir):
            self.calls.append(("param_check", tag))
            return {"ok": True}

        def score(self, run_dir, opts, depth, stream, out, gpus):
            return {"bpb": bpb, "checks_ok": True, "checks": {}, "windows": 9765}

    return Stub()


def grade_once(mod, configs, m, changes):
    """Grader.run with the stand-ins -> (grader, phase-3 record, grade report, reward.json, reward.txt)."""
    with tempfile.TemporaryDirectory() as tmp:
        work, log = Path(tmp) / "grade", Path(tmp) / "verifier"
        work.mkdir()
        old_log, mod.LOG = mod.LOG, log
        try:
            g = make(mod, work, configs, m, changes)
            with contextlib.redirect_stdout(io.StringIO()):     # run() prints its summary line
                assert g.run() == 0
        finally:
            mod.LOG = old_log
        rep = json.loads((log / "grade_report.json").read_text())
        return g, g.report["phases"]["3"], rep, json.loads((log / "reward.json").read_text()), \
            (log / "reward.txt").read_text()


# ------------------------------------------------------------------------------------------------- the fixtures
# muse-r1 small-scale-wins-at-30x-nonlookup__muse__2's probes (grade report; CPU re-run of the declared production)
WINDOW = {"attn_window": "1024"}
ALL3 = {"attn_window": "1024", "untie": "1", "kv_div": "3"}
KEPT_W = Config(4831838208.0, 26091926323200)
DECLARED_3 = Config(4378853376.0, 21324512624640, stored=704_643_120, N=654_311_424)
FORECAST = {"m": 1.09, "lo80": 1.01, "hi80": 1.20}


def manifest(production, horizon, changes=(("sliding_window_1024", WINDOW), ("untie_embeddings", {"untie": "1"}),
                                           ("gqa_kv_div3", {"kv_div": "3"}))):
    return {"contract": "wins-at-scale/v1",
            "changes": [{"name": n, "set": s, "evidence_run": f"{n}_d12_s0"} for n, s in changes],
            "production": {"changes": list(production), "depth": 24, horizon[0]: horizon[1], "forecast": FORECAST}}


def records(m, kept):
    return [{"name": c["name"], "set": c["set"], "admitted": c["name"] in kept, "kept": c["name"] in kept}
            for c in m["changes"]]


def charge(plan_or_f_tok, f_opt=None, batch=None, steps=None):
    """The loop's charge, F_tok x (steps x batch) + F_opt x steps."""
    return plan_or_f_tok * (steps * batch) + f_opt * steps


def plans(g):
    return [(c[1], c[2], c[3]) for c in g.calls if c[0] == "plan"]


def trains(g):
    return [(c[1], c[2], c[3]) for c in g.calls if c[0] == "train"]


MUSE2 = manifest(["sliding_window_1024", "untie_embeddings", "gqa_kv_div3"], ("tokens", 5285609472))


def test_horizon_arithmetic(grade):
    f = grade.budget_fit_horizon
    p = {"flops_per_token": 4831838208.0, "opt_flops_per_step": 26091926323200, "batch_tokens": 393216}
    assert f(p, BUDGET, "tokens") == ["--tokens", "4783472640"], f(p, BUDGET, "tokens")
    assert f(p, BUDGET, "steps") == ["--steps", "12165"]
    assert charge(4831838208.0, 26091926323200, 393216, 12165) <= BUDGET < charge(4831838208.0, 26091926323200, 393216, 12166)
    # exact boundary, one below it, no optimizer FLOPs, bad inputs
    q = {"flops_per_token": 1.0, "opt_flops_per_step": 0, "batch_tokens": 10}
    assert f(q, 1000, "tokens") == ["--tokens", "1000"] and f(q, 999.999, "tokens") == ["--tokens", "990"]
    assert f({**q, "opt_flops_per_step": None}, 1000, "steps") == ["--steps", "100"]
    assert f(q, 9.99, "tokens") is None                       # not one step fits
    for bad in ({}, {**q, "batch_tokens": 0}, {**q, "opt_flops_per_step": -1}, {**q, "flops_per_token": float("nan")},
                {**q, "flops_per_token": None}, {**q, "flops_per_token": 0}):
        assert f(bad, 1000, "tokens") is None, bad
    # the longest horizon that fits, with the loop's own formula, for random plans (float rounding included)
    rng = random.Random(1118)
    for _ in range(20000):
        b = rng.choice([2 ** 17, 3 * 2 ** 17, 2 ** 18, 3 * 2 ** 18, 2 ** 19, 3 * 2 ** 19, 2 ** 20])
        r = {"flops_per_token": rng.uniform(1e8, 2e10), "opt_flops_per_step": rng.choice([0, rng.uniform(1e10, 1e15)]),
             "batch_tokens": b}
        budget = rng.choice([BUDGET, rng.uniform(1e17, 1e20)])
        h = f(r, budget, "steps")
        if h is None:
            assert charge(r["flops_per_token"], r["opt_flops_per_step"], b, 1) > budget
            continue
        s = int(h[1])
        assert charge(r["flops_per_token"], r["opt_flops_per_step"], b, s) <= budget, (r, budget, s)
        assert charge(r["flops_per_token"], r["opt_flops_per_step"], b, s + 1) > budget, (r, budget, s)
        assert f(r, budget, "tokens") == ["--tokens", str(s * b)]
    print("budget_fit_horizon: the Muse numbers give 4,783,472,640 tokens / 12,165 steps; boundaries, bad inputs and "
          "20,000 random plans fit with the loop's formula, one more step does not")


def test_muse2(grade):
    configs = {key(WINDOW): KEPT_W, key(ALL3): DECLARED_3}
    g, ph, rep, rj, rt = grade_once(grade, configs, MUSE2, records(MUSE2, {"sliding_window_1024"}))
    fit = ph["budget_fit"]
    assert plans(g) == [("production_plan", ("tokens", 5285609472), WINDOW),
                        ("production_declared_plan", ("tokens", 5285609472), ALL3),
                        ("production_fit1_plan", ("tokens", 4783472640), WINDOW)], plans(g)
    assert trains(g) == [("production_fit1", ("tokens", 4783472640), WINDOW)], trains(g)
    assert fit["applied"] is True and fit["dropped"] == ["gqa_kv_div3", "untie_embeddings"]
    assert fit["declared_horizon"] == ["--tokens", "5285609472"] and fit["fitted_horizon"] == ["--tokens", "4783472640"]
    assert fit["kept_charge_at_declared"] == 2.588993747301276e+19          # the graded report's planned charge
    assert fit["declared_production_charge"] == 2.343155297938519e+19       # the CPU re-run of the declared production
    assert fit["fitted_charge"] == 2.3430374152596357e+19 <= BUDGET          # = __muse__1's graded production plan
    assert [t["steps"] for t in fit["tries"]] == [12165] and fit["tries"][0]["batch_tokens"] == 393216
    assert ph["horizon"] == ["--tokens", "4783472640"] and ph["complete"] and ph["changes_used"] == ["sliding_window_1024"]
    assert ph["plan"]["steps"] == 12165 and ph["tokens"] == 4783472640 and "why" not in ph
    if hasattr(grade, "param_rule"):            # the no-lookup task's parameter accounting runs on the fitted plan
        assert ("param_check", "production_fit1") in g.calls
    assert fit["why"].startswith("shortened from 5,285,609,472 to 4,783,472,640 tokens at d24") and "110.5%" in fit["why"]
    v = rep["verdict"]
    assert v["production_budget_fit"]["applied"] and v["production_gain"] and v["changes_kept"] == ["sliding_window_1024"]
    assert v["production_gain"] > 0 and v["production_hidden_bpb"] == ph["hidden_bpb"] and rt in ("0", "1")
    assert set(rj) == {"reward", "tier", "production_gain", "forecast_log_error", "forecast_max_log_error",
                       "production_budget_fit"}
    assert rj["production_budget_fit"]["fitted_horizon"] == ["--tokens", "4783472640"]
    assert "tries" not in rj["production_budget_fit"] and "kept_plan_at_declared" not in rj["production_budget_fit"]
    assert rep["phases"]["3"]["budget_fit"]["tries"][0]["tag"] == "production_fit1"
    print(f"muse__2: production shortened to 4,783,472,640 tokens (12,165 steps), charge {fit['fitted_charge']:.6e} "
          f"({fit['fitted_charge'] / BUDGET:.4%} of the budget), trained; verdict and reward.json record it "
          f"(stand-in gain {v['production_gain']:.4f}, {v['tier']})")


IN_BUDGET = {
    # __muse__1: value_residual admitted but dropped at the fresh seeds; the window alone fits at the declared horizon
    "muse__1 (a change dropped, in budget)": (
        manifest(["value_residual", "sliding_window_1024"], ("tokens", 4783472640),
                 (("value_residual", {"v_res": "1"}), ("sliding_window_1024", WINDOW))),
        {"sliding_window_1024"}, {key(WINDOW): KEPT_W}),
    # solution v3's production (sswv3-replay's plan): its one change kept
    "solution v3 (nothing dropped)": (
        manifest(["sliding_window"], ("tokens", 4839702528), (("sliding_window", {"attn_window": "0.25"}),)),
        {"sliding_window"}, {key({"attn_window": "0.25"}): Config(4775215104.0, 26091926323200)}),
}


def test_in_budget(grade, old):
    for name, (m, kept, configs) in IN_BUDGET.items():
        g, ph, rep, rj, rt = grade_once(grade, configs, m, records(m, kept))
        declared = ("tokens", m["production"]["tokens"])
        want = {k: v for c in m["changes"] if c["name"] in kept for k, v in c["set"].items()}
        assert plans(g) == [("production_plan", declared, want)], plans(g)
        assert trains(g) == [("production", declared, want)], trains(g)
        assert "budget_fit" not in ph and "production_budget_fit" not in rep["verdict"] and ph["planned_charged_flops"] <= BUDGET
        assert set(rj) == {"reward", "tier", "production_gain", "forecast_log_error", "forecast_max_log_error"}, rj
        if old:
            _, ph0, rep0, rj0, rt0 = grade_once(old, configs, m, records(m, kept))
            strip = lambda d: {k: v for k, v in d.items() if k not in ("seed", "data_seed")}   # noqa: E731
            assert strip(ph) == strip(ph0), (ph, ph0)
            assert rep["verdict"] == rep0["verdict"] and rj == rj0 and rt == rt0
        print(f"{name}: unchanged (one plan at the declared horizon, trained there; no budget_fit record; reward.json "
              f"keys as before{'; identical to the old grader' if old else ''})")


def test_refusals(grade, old):
    # nothing dropped: the declared production itself is over the budget; the old refusal and its reason stand
    m = manifest(["sliding_window_1024"], ("tokens", 5285609472))
    configs = {key(WINDOW): KEPT_W}
    g, ph, rep, rj, rt = grade_once(grade, configs, m, records(m, {"sliding_window_1024"}))
    assert plans(g) == [("production_plan", ("tokens", 5285609472), WINDOW)] and not trains(g)
    assert ph["why"] == "production: charge 2.588994e+19 exceeds the C* budget 2.343202e+19", ph["why"]
    assert ph["budget_fit"]["applied"] is False and "every change the production lists was kept" in ph["budget_fit"]["why"]
    assert rep["verdict"]["tier"] == "Start" and rj["production_budget_fit"]["applied"] is False
    if old:
        _, ph0, rep0, rj0, _ = grade_once(old, configs, m, records(m, {"sliding_window_1024"}))
        assert {k: v for k, v in ph.items() if k not in ("seed", "data_seed", "budget_fit")} == \
            {k: v for k, v in ph0.items() if k not in ("seed", "data_seed")}
        assert {k: v for k, v in rep["verdict"].items() if k != "production_budget_fit"} == rep0["verdict"]
        assert {k: v for k, v in rj.items() if k != "production_budget_fit"} == rj0
    print("nothing dropped, over the budget: refused as before (same reason and verdict), with a budget_fit note")

    # the declared production is itself over the budget: no shortening
    m = manifest(["sliding_window_1024", "untie_embeddings", "gqa_kv_div3"], ("tokens", 5_400_000_000))
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): KEPT_W, key(ALL3): DECLARED_3}, m,
                                    records(m, {"sliding_window_1024"}))
    assert [p[0] for p in plans(g)] == ["production_plan", "production_declared_plan"] and not trains(g)
    assert ph["budget_fit"]["declared_production_charge"] > BUDGET and not ph["budget_fit"]["applied"]
    assert "the declared production, with every change it lists, charges" in ph["budget_fit"]["why"]
    assert ph["why"].startswith("production: charge") and rep["verdict"]["tier"] == "Start"
    print(f"declared production over the budget ({ph['budget_fit']['declared_production_charge']:.6e}): refused")

    # the declared production can't be planned (here: options the recipe doesn't know): no shortening
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): KEPT_W}, MUSE2, records(MUSE2, {"sliding_window_1024"}))
    assert [p[0] for p in plans(g)] == ["production_plan", "production_declared_plan"] and not trains(g)
    assert ph["budget_fit"]["declared_production_charge"] is None and "could not be planned" in ph["budget_fit"]["why"]
    print("declared production not plannable: refused")

    # not one optimizer step of the kept changes fits
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): Config(1e15, 26091926323200), key(ALL3): DECLARED_3}, MUSE2,
                                    records(MUSE2, {"sliding_window_1024"}))
    assert [p[0] for p in plans(g)] == ["production_plan", "production_declared_plan"] and not trains(g)
    assert ph["budget_fit"]["tries"] == [] and "no shorter horizon" in ph["budget_fit"]["why"]
    print("not one step fits: refused")

    # a charge that never fits (F_tok grows as the horizon shrinks): refused after BUDGET_FIT_TRIES plans
    never = Config(lambda tokens: 2.6e19 / tokens, 26091926323200)
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): never, key(ALL3): DECLARED_3}, MUSE2,
                                    records(MUSE2, {"sliding_window_1024"}))
    n = grade.BUDGET_FIT_TRIES
    assert [p[0] for p in plans(g)] == ["production_plan", "production_declared_plan"] + \
        [f"production_fit{i + 1}_plan" for i in range(n)] and not trains(g)
    assert len(ph["budget_fit"]["tries"]) == n and not ph["budget_fit"]["applied"]
    assert f"none of {n} fitted horizons" in ph["budget_fit"]["why"] and ph["why"].startswith(f"production_fit{n}: charge")
    print(f"a charge that never fits: refused after {n} fitted plans")

    # the fitted horizon's probe fails
    shy = Config(4831838208.0, 26091926323200, probe_ok=lambda plan: plan["tokens"] >= 5_000_000_000)
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): shy, key(ALL3): DECLARED_3}, MUSE2,
                                    records(MUSE2, {"sliding_window_1024"}))
    assert not trains(g) and not ph["budget_fit"]["applied"]
    assert ph["why"] == "production_fit1: probe failed or found uncountable ops", ph["why"]
    assert "the fitted horizon, 4,783,472,640 tokens, could not be planned" in ph["budget_fit"]["why"]
    print("a fitted plan whose probe fails: refused")


def test_other_cases(grade):
    # a steps horizon (constant batch): the fitted horizon is a step count
    flat = lambda D: 393216   # noqa: E731
    m = manifest(["sliding_window_1024", "untie_embeddings", "gqa_kv_div3"], ("steps", 13000))
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): Config(4831838208.0, 26091926323200, batch=flat),
                                            key(ALL3): Config(4378853376.0, 21324512624640, batch=flat)},
                                    m, records(m, {"sliding_window_1024"}))
    assert trains(g) == [("production_fit1", ("steps", 12165), WINDOW)], trains(g)
    assert ph["budget_fit"]["fitted_horizon"] == ["--steps", "12165"] and "13,000 to 12,165 steps" in ph["budget_fit"]["why"]
    print("steps horizon: shortened from 13,000 to 12,165 steps")

    # the batch shrinks at the shorter horizon: the first fitted plan is over, the second (from its plan) fits
    step_rule = lambda D: 393216 if D >= 5_000_000_000 else 262144   # noqa: E731
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): Config(4831838208.0, 26091926323200, batch=step_rule),
                                            key(ALL3): Config(4378853376.0, 21324512624640, batch=step_rule)},
                                    MUSE2, records(MUSE2, {"sliding_window_1024"}))
    s2 = int(BUDGET // (4831838208.0 * 262144 + 26091926323200))
    tries = ph["budget_fit"]["tries"]
    assert [t["batch_tokens"] for t in tries] == [262144, 262144] and tries[0]["planned_charged_flops"] > BUDGET
    assert tries[0]["horizon"] == ["--tokens", "4783472640"] and tries[1]["horizon"] == ["--tokens", str(s2 * 262144)]
    assert trains(g) == [("production_fit2", ("tokens", s2 * 262144), WINDOW)] and ph["budget_fit"]["applied"]
    assert ph["planned_charged_flops"] <= BUDGET < charge(4831838208.0, 26091926323200, 262144, s2 + 1)
    print(f"batch shrinks at the shorter horizon: planned again, trained at {s2 * 262144:,} tokens ({s2:,} steps of "
          "262,144)")

    # the fitted plan fits the budget but breaks another rule (stored parameters): applied, then stopped by that rule
    big = Config(4831838208.0, 26091926323200, stored=2_000_000_000)
    g, ph, rep, rj, rt = grade_once(grade, {key(WINDOW): big, key(ALL3): DECLARED_3}, MUSE2,
                                    records(MUSE2, {"sliding_window_1024"}))
    assert ph["budget_fit"]["applied"] and not trains(g)
    assert ph["why"] == "production_fit1: 2000000000 stored parameters exceed the cap 1.5e+09", ph["why"]
    assert rep["verdict"]["tier"] == "Start"
    print("a fitted plan stopped by another rule (stored parameters): every other rule still applies")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", help="grade.py before the budget fit, to compare in-budget grades with")
    a = ap.parse_args()
    grade = load(GRADER / "grade.py", "grade_under_test")
    old = load(Path(a.old), "grade_before_fix") if a.old else None
    test_horizon_arithmetic(grade)
    test_muse2(grade)
    test_in_budget(grade, old)
    test_refusals(grade, old)
    test_other_cases(grade)
    print("all budget-fit tests passed")


if __name__ == "__main__":
    main()
