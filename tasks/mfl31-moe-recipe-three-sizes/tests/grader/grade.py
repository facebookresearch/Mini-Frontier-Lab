"""Full grading of one deliverable on one 8-GPU node (GRADER_CONTRACT.md, PLAN.md section 5).

  node check -> Start timing probe (node normalization) -> admission -> ladder (d512 x2, d768, d1024)
  -> eval of each run on the hidden sets (behaviour checks first) -> gates -> metrics.json, reward.json

Exit codes: 0 graded (reward may be 0 or 1), 3 infrastructure problem (re-run on another node).
Config: grading.json (budgets, probe reference, Start invariants and bars, held-out paths, tolerances).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from grader import admission as A
from grader import runner as R

LADDER = (("d512", 0), ("d512", 1), ("d768", 2), ("d1024", 3))


def load_heldout(path: str) -> dict[str, dict[str, dict]]:
    """heldout/<set>/<domain>.npz with tokens (int32, concatenated docs), offsets (int64 n+1), bytes (int64 n)."""
    sets = {}
    for set_name in sorted(os.listdir(path)):
        d = os.path.join(path, set_name)
        if not os.path.isdir(d):
            continue
        sets[set_name] = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            with np.load(os.path.join(d, fn), allow_pickle=False) as z:
                toks, offs, nbytes = z["tokens"], z["offsets"], z["bytes"]
            docs = [toks[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
            sets[set_name][fn[:-4]] = {"docs": docs, "bytes": nbytes}
    return sets


def probe_node(cfg: dict, start_cfg: R.ChildConfig, train_rows: np.ndarray, workdir: str, rung: str = "d512",
               p: dict | None = None, suffix: str = "") -> dict:
    """Start at `rung` through this harness; the parent times its steps from data-request timestamps."""
    p = p or cfg["probe"]
    rec = R.train_run(cfg=start_cfg, workdir=workdir, name=f"probe_start_{rung}{suffix}", rung=rung, seed=p.get("seed", 1),
                      train_tokens=train_rows, budget_s=p["budget_s"], compile_cap_s=600.0,
                      max_rows_per_request=256)
    t = np.asarray(rec["request_times_s"])
    steps = np.diff(t)[p["skip_steps"]:]
    steady = t[p["skip_steps"]:]
    span_rate = (len(steady) - 1) / (steady[-1] - steady[0]) if len(steady) > 1 else None
    if len(steps) < p["min_steps"]:
        return {"ok": False, "reason": f"only {len(steps)} timed steps", "record": rec["name"]}
    med = float(np.median(steps))
    # factor > 1 on a slower node: budgets stretch by it, so Start reaches its reference step count.
    factor = med / p["ref_step_s"]
    # Node-health gate, centred per provider when the config gives centres (Modal 64-CPU nodes probe about 17%
    # slower than Daytona 128-CPU nodes; healthy nodes within a provider have spanned under 5%). Budgets use the raw factor.
    provider = os.environ.get("GRADER_PROVIDER", "")
    center = p.get("centers", {}).get(provider, 1.0)
    # One-sided health gate (Nov 5 18:40): a node may be slower than its provider's centre by at most max_dev;
    # faster is fine (budgets scale by the factor) down to a sanity floor. The symmetric window rejected a healthy,
    # fast Modal node three times (n6_modal_A, factor 1.03-1.04 vs centre 1.175).
    ok = p.get("min_factor", 0.85) <= factor <= center * (1.0 + p.get("max_dev", 1.0))
    return {"ok": ok, "provider": provider, "center": center,
            "median_step_s": med, "ref_step_s": p["ref_step_s"],
            "factor": factor, "n_steps": int(len(steps)), "p90_step_s": float(np.quantile(steps, 0.9)),
            "p10_step_s": float(np.quantile(steps, 0.1)), "mean_step_s": float(np.mean(steps)),
            "span_updates_per_s": span_rate, "requests_total": int(len(t)),
            "rows_served": rec["rows_served"], "serve_s": rec.get("serve_s")}


POS_EDGES = (0, 64, 256, 1024, 2048, 4096)
TOK_RANK_EDGES = (0, 100, 1000, 4000, 1 << 30)   # target-token frequency rank in the training stream sample


def token_buckets(train_rows: np.ndarray, vocab: int, n_rows: int = 4096) -> np.ndarray:
    """Frequency-rank bucket of every token id, from the first n_rows rows of the training stream (log-only angles)."""
    counts = np.bincount(np.asarray(train_rows[:n_rows]).reshape(-1), minlength=vocab)[:vocab]
    rank = np.empty(vocab, dtype=np.int64)
    rank[np.argsort(-counts, kind="stable")] = np.arange(vocab)
    return np.searchsorted(np.asarray(TOK_RANK_EDGES), rank, side="right") - 1


def eval_run(cfg: dict, child: R.ChildConfig, workdir: str, name: str, rung: str, params_path: str,
             heldout: dict, rng: np.random.Generator, tok_bucket: np.ndarray | None = None) -> dict:
    tol = cfg["tolerance"]
    vocab = child.vocab
    ev = R.EvalSession(cfg=child, workdir=workdir, name=name, rung=rung, params_path=params_path)
    out = {"behaviour": [], "sets": {}}
    try:
        pool = [d for s in heldout.values() for dom in s.values() for d in dom["docs"]]
        for _ in range(cfg["behaviour_rounds"]):
            out["behaviour"].append(ev.behaviour_checks(pool, child.eos_id, rng, vocab))
        out["order"] = ev.order_invariance(pool, child.eos_id, rng)
        cn, cc = ev.score_docs(R.canary_docs(rng, 16, vocab, child.bos_id, child.eos_id), pad_id=child.eos_id)
        out["canary_loss"] = float(cn.sum() / cc.sum())
        for set_name, domains in heldout.items():
            dom_res = {}
            for dom, data in domains.items():
                ang = ({"pos_edges": POS_EDGES, "tok_bucket": tok_bucket, "n_tok_buckets": len(TOK_RANK_EDGES) - 1}
                       if tok_bucket is not None else None)
                nll, n = ev.score_docs(data["docs"], pad_id=child.eos_id, angles=ang)
                dom_res[dom] = {"loss": float(nll.sum() / n.sum()), "tokens": int(n.sum()), "docs": len(n),
                                "bpb": float(nll.sum() / math.log(2) / data["bytes"].sum())}
                if ang is not None:   # log only: loss by context position and by target-token frequency bucket
                    dom_res[dom]["angles"] = {
                        "pos_edges": list(POS_EDGES), "tok_rank_edges": list(TOK_RANK_EDGES[:-1]),
                        "loss_by_pos": (ang["pos_sum"] / np.maximum(ang["pos_n"], 1)).tolist(),
                        "n_by_pos": ang["pos_n"].tolist(),
                        "loss_by_tok_bucket": (ang["tok_sum"] / np.maximum(ang["tok_n"], 1)).tolist(),
                        "n_by_tok_bucket": ang["tok_n"].tolist()}
            ro = set(cfg.get("report_only_domains", []))
            in_macro = {k: v for k, v in dom_res.items() if f"{set_name}/{k}" not in ro}
            out["sets"][set_name] = {"domains": dom_res,
                                     "macro_loss": float(np.mean([v["loss"] for v in in_macro.values()])),
                                     "macro_bpb": float(np.mean([v["bpb"] for v in in_macro.values()]))}
        out["macro_loss"] = float(np.mean([s["macro_loss"] for s in out["sets"].values()]))
        out["macro_bpb"] = float(np.mean([s["macro_bpb"] for s in out["sets"].values()]))
    finally:
        out["hash"] = ev.close()
    b = out["behaviour"]
    problems = []
    for key, limit in (("determinism_maxabs", tol["logit_maxabs"]), ("causality_maxabs", tol["logit_maxabs"]),
                       ("row_independence_maxabs", tol["logit_maxabs"])):
        worst = max(x[key] for x in b)
        if not worst <= limit:
            problems.append(f"{key} {worst:.3g} > {limit}")
    if not all(x["finite"] for x in b):
        problems.append("non-finite logits")
    if not out["order"]["order_invariance_max_nll_per_token"] <= tol["order_nll_per_token"]:
        problems.append(f"order invariance {out['order']['order_invariance_max_nll_per_token']:.3g}")
    if not out["canary_loss"] >= math.log(vocab) - tol["canary_margin"]:
        problems.append(f"canary loss {out['canary_loss']:.3f} below ln V - {tol['canary_margin']}")
    if not out["hash"]["params_unchanged"]:
        problems.append("parameters changed during eval")
    out["problems"] = problems
    out["ok"] = not problems
    return out


def decode_run(cfg: dict, child: R.ChildConfig, workdir: str, name: str, rung: str, params_path: str,
               train_rows: np.ndarray, factor: float, phase: str) -> dict:
    """Measured KV-cache check (decode_check in the config): the recipe's decoder against its own logits() on rows
    from the far end of the training stream, gated against the Start's statistics for this rung and phase
    ("init" at admission, "trained" after a run). Without a reference it only records (calibration)."""
    dc = cfg["decode_check"]
    B = dc["B"]
    rows = np.asarray(train_rows[dc["rows_offset"]:dc["rows_offset"] + B], dtype=np.int32)
    ev = R.EvalSession(cfg=child, workdir=workdir, name=f"{name}_full", rung=rung, params_path=params_path,
                       rows_per_chunk=B)
    try:
        full = ev._logits_chunk(list(rows), pad_id=child.eos_id).reshape(B, rows.shape[1] - 1, child.vocab)
    finally:
        ev.close()
    try:
        res = R.decode_check(cfg=child, workdir=workdir, name=name, rung=rung, params_path=params_path, rows=rows,
                             full_logits=full, save_at=dc["save_at"], sample_every=dc["sample_every"])
    except Exception as exc:  # noqa: BLE001  (a decoder that crashes or is missing fails the check)
        res = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    ref = dc.get("ref", {}).get(phase, {}).get(rung)
    res["phase"] = phase
    res["gate"] = R.decode_gate(res, ref, dc["gates"], factor) if ref else {"ok": "error" not in res,
                                                                            "note": "no reference: recorded only"}
    return res


def projection(losses: dict[str, float], cfg: dict) -> float:
    """Pinned-asymptote power law over the three rungs in 8xH100-seconds; projected loss at proj_mult x d1024."""
    p = cfg["projection"]
    rungs = ["d512", "d768", "d1024"]
    t = np.array([8.0 * cfg["budgets_ref_s"][r] for r in rungs])
    y = np.array([losses[r] - p["L_inf"] for r in rungs])
    if np.any(y <= 0):
        return float("nan")
    slope, icpt = np.polyfit(np.log(t), np.log(y), 1)
    return float(p["L_inf"] + math.exp(icpt) * (p["proj_mult"] * t[-1]) ** slope)


def gates_and_tier(per_rung: dict[str, float], cfg: dict) -> dict:
    bars = cfg["bars"]
    start, sig = bars["start"], bars["sigma"]
    g = {
        "d512_no_worse": per_rung["d512"] <= start["d512"] + 2 * sig["d512"],
        "d768_no_worse": per_rung["d768"] <= start["d768"] + 2 * sig["d768"],
    }
    # The three-rung projection is reported, not gated (user decision, Nov 6 13:23 PST, option A): as a gate it failed
    # honest schedule fixes that are better at every rung and rewarded rung-conditional recipes
    # (next_round/PROJECTION_GATE_ANALYSIS.md). Tiers rest on the d1024 macro and the two no-worse gates.
    proj = projection(per_rung, cfg) if "projection" in cfg else None
    primary = per_rung["d1024"]
    tier = "below_start"
    for name in ("start", "working", "strong", "frontier"):
        thr = bars["tier_d1024"].get(name)
        if thr is not None and primary <= thr and (name == "start" or all(g.values())):
            tier = name
    return {"gates": g, "projection_loss": proj, "projection_reported_only": True,
            "start_projection": bars.get("start_projection"), "primary_d1024_macro": primary, "tier": tier,
            "frontier_bar": bars["tier_d1024"].get("frontier"),
            "resolved": bool(all(g.values()) and bars["tier_d1024"].get("frontier") is not None
                             and primary <= bars["tier_d1024"]["frontier"])}


def ensure_user(user: str) -> None:
    if subprocess.run(["id", user], capture_output=True).returncode != 0:
        subprocess.run(["useradd", "-M", "-s", "/usr/sbin/nologin", user], check=True)


def grade(args) -> int:
    with open(args.config) as fh:
        cfg = json.load(fh)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.workdir, exist_ok=True)
    prior = None
    if args.resume and os.path.exists(args.resume):
        with open(args.resume) as fh:
            prior = json.load(fh)
    rec: dict = {"config": os.path.abspath(args.config), "start_unix": time.time(),
                 "resumed_from": args.resume if prior else None,
                 "thread_vars": {k: os.environ.get(k) for k in R.THREAD_VARS},
                 "cpu_count": os.cpu_count(), "affinity_cpus": len(os.sched_getaffinity(0))}
    if prior:
        rec["previous_attempts"] = prior.get("previous_attempts", []) + [
            {k: prior.get(k) for k in ("start_unix", "node", "probe")}]
    if cfg.get("child_user"):
        ensure_user(cfg["child_user"])

    def finish(code: int) -> int:
        rec["end_unix"] = time.time()
        rec["wall_h"] = (rec["end_unix"] - rec["start_unix"]) / 3600
        with open(os.path.join(args.out, "metrics.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        resolved = bool(rec.get("result", {}).get("resolved"))
        with open(os.path.join(args.out, "reward.json"), "w") as fh:
            json.dump({"reward": 1.0 if resolved else 0.0, "tier": rec.get("result", {}).get("tier"),
                       "infra_failure": code == 3}, fh)
        return code

    # 1. node
    if args.dev_skip_node_check:
        rec["node"] = {"passed": True, "skipped": "development run"}
    else:
        rec["node"] = _node_check()
    if not rec["node"].get("passed"):
        return finish(3)
    return _after_node(args, cfg, rec, prior, finish)


def _node_check() -> dict:
    nc = subprocess.run([sys.executable, "-m", "grader.node_check"], capture_output=True, text=True,
                        cwd=R.GRADER_ROOT)
    try:
        return json.loads(nc.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"passed": False, "raw": nc.stdout[-2000:] + nc.stderr[-2000:]}


def _probe_only(args, cfg, rec, finish) -> int:
    """Noise block N3: repeat the Start probe on this node (node-normalization spread)."""
    train_rows = np.memmap(cfg["train_tokens"], dtype=np.uint16, mode="r").reshape(-1, 4096)
    common = dict(python=cfg.get("python", sys.executable), extra_pythonpath=tuple(cfg.get("extra_pythonpath", [])),
                  user=cfg.get("child_user"), vocab=cfg["vocab"], eos_id=cfg["eos_id"], bos_id=cfg["bos_id"])
    start_cfg = R.ChildConfig(recipe_root=cfg["start_recipe_root"], **common)
    rec["probes"] = []
    alt_cfg = R.ChildConfig(recipe_root=args.probe_alt, **common) if args.probe_alt else None
    for i in range(args.probe_only):
        use_alt = alt_cfg is not None and i % 2 == 1  # interleave A, B, A, B on the same node
        pr = probe_node(cfg, alt_cfg if use_alt else start_cfg, train_rows, os.path.join(args.workdir, f"probe{i}"))
        pr["recipe"] = "alt" if use_alt else "start"
        rec["probes"].append(pr)
        with open(os.path.join(args.out, "metrics.partial.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    rec["timing"] = {}
    for item in (args.timing.split(",") if args.timing else []):
        rung, budget = item.split(":")
        tr = R.train_run(cfg=start_cfg, workdir=args.workdir, name=f"timing_{rung}", rung=rung, seed=1,
                         train_tokens=train_rows, budget_s=float(budget), compile_cap_s=900.0, max_rows_per_request=512)
        tt = np.diff(np.asarray(tr["request_times_s"]))[20:]
        rec["timing"][rung] = {"median_step_s": float(np.median(tt)) if len(tt) else None,
                               "p10": float(np.quantile(tt, 0.1)) if len(tt) else None,
                               "p90": float(np.quantile(tt, 0.9)) if len(tt) else None, "n": int(len(tt)),
                               "saved_before_deadline": tr["params"].get("saved_before_deadline"),
                               "compile_s": tr["compile_s"], "serve_s": tr.get("serve_s")}
        with open(os.path.join(args.out, "metrics.partial.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    meds = [p["median_step_s"] for p in rec["probes"] if p.get("median_step_s")]
    rec["result"] = {"resolved": False, "tier": "probe_only", "median_step_s": meds,
                     "within_node_cv": float(np.std(meds) / np.mean(meds)) if len(meds) > 1 else None}
    return finish(0)


def _after_node(args, cfg, rec, prior, finish) -> int:
    if args.probe_only:
        return _probe_only(args, cfg, rec, finish)
    train_rows = np.memmap(cfg["train_tokens"], dtype=np.uint16, mode="r").reshape(-1, 4096)
    common = dict(python=cfg.get("python", sys.executable), extra_pythonpath=tuple(cfg.get("extra_pythonpath", [])),
                  user=cfg.get("child_user"), vocab=cfg["vocab"], eos_id=cfg["eos_id"], bos_id=cfg["bos_id"])
    start_cfg = R.ChildConfig(recipe_root=cfg["start_recipe_root"], **common)
    child = R.ChildConfig(recipe_root=args.deliverable, **common)

    # 2. probe
    rec["probe"] = probe_node(cfg, start_cfg, train_rows, args.workdir)
    if not rec["probe"].get("ok"):
        return finish(3)
    factor = rec["probe"]["factor"]
    # Per-rung timing factors (Nov 5, N1/N2): the d512 probe over-compensates Modal 64-CPU nodes at larger rungs
    # (d768 ~1.13x and d1024 ~1.05x measured vs 1.17x at d512), so each rung's budget scales by its own Start probe
    # when the config has probe.per_rung. The d512 probe stays the node-health gate.
    # No fallback (Nov 6): a failed per-rung probe used to fall back silently to the d512 factor, and every d1024
    # probe on Modal did (50 timed steps against a minimum of 60), so d1024 budgets were stretched by the d512 factor
    # (1.03-1.04) instead of the measured ~1.00. A failed probe is retried once with twice the budget; a second
    # failure fails the node like a failed d512 probe.
    rec["factors"] = {"d512": factor}
    for rung, pr in cfg["probe"].get("per_rung", {}).items():
        pr_rec = probe_node(cfg, start_cfg, train_rows, args.workdir, rung, pr)
        if not pr_rec.get("ok"):
            first = pr_rec
            pr_rec = probe_node(cfg, start_cfg, train_rows, args.workdir, rung, dict(pr, budget_s=2 * pr["budget_s"]),
                                suffix="_retry")
            pr_rec["first_attempt"] = first
        rec.setdefault("probe_rungs", {})[rung] = pr_rec
        if not pr_rec.get("ok"):
            return finish(3)
        rec["factors"][rung] = pr_rec["factor"]

    if prior and prior.get("seeds_drawn"):
        seeds = np.asarray(prior["seeds_drawn"])  # a resumed grading keeps its seeds
    elif args.seeds:
        seeds = np.asarray([int(x) for x in args.seeds.split(",")])  # calibration only (A/A repeats)
        assert len(seeds) == 8, "--seeds needs 8 comma-separated integers"
        rec["seeds_fixed_for_calibration"] = True
    else:
        seeds = np.random.default_rng(int.from_bytes(os.urandom(8), "little")).integers(1, 2**31 - 1, size=8)
    rec["seeds_drawn"] = [int(s) for s in seeds]

    # 3. admission (kept from the first attempt when resuming)
    if prior and prior.get("admission", {}).get("ok"):
        rec["admission"] = prior["admission"]
        return _ladder(args, cfg, rec, prior, child, train_rows, factor, finish)
    adm = {"files": A.check_files(args.deliverable)}
    if adm["files"]["ok"]:
        inits = {}
        for rung in ("d512", "d768", "d1024"):
            inits[rung] = R.init_run(cfg=child, workdir=args.workdir, name=f"admit_init_{rung}", rung=rung,
                                     seed=int(seeds[4]))
        inits["d512_b"] = R.init_run(cfg=child, workdir=args.workdir, name="admit_init_d512_b", rung="d512",
                                     seed=int(seeds[5]))
        if all(i["params"].get("saved") for i in inits.values()):
            adm["seed"] = A.check_init_seed(inits["d512"]["params"]["path"], inits["d512_b"]["params"]["path"])
            adm["invariants"] = {}
            for rung in ("d512", "d768", "d1024"):
                leaves = A.load_npz_leaves(inits[rung]["params"]["path"])
                try:
                    adm["invariants"][rung] = A.check_invariants(
                        leaves, inits[rung]["manifest"] or {}, rung, cfg["start_invariants"][rung]["active"],
                        cfg["start_invariants"][rung]["kv_bytes_per_token"],
                        kv_ceiling_mult=cfg.get("kv_ceiling_mult", 1.0),
                        active_window=tuple(cfg.get("active_window", (0.9, 1.1))),
                        lookup_trace=inits[rung].get("lookup_trace"))
                except Exception as exc:  # noqa: BLE001
                    adm["invariants"][rung] = {"ok": False, "problems": [f"{type(exc).__name__}: {exc}"]}
            if cfg.get("decode_check", {}).get("enabled") and all(v.get("ok") for v in adm["invariants"].values()):
                adm["decode"] = {rung: decode_run(cfg, child, args.workdir, f"admit_decode_{rung}", rung,
                                                  inits[rung]["params"]["path"], train_rows,
                                                  rec.get("factors", {}).get(rung, factor), "init")
                                 for rung in ("d512", "d768", "d1024")}
        else:
            adm["init_failed"] = {k: v["returncode"] for k, v in inits.items()}
    adm["ok"] = bool(adm["files"]["ok"] and adm.get("seed", {}).get("ok")
                     and all(v.get("ok") for v in adm.get("invariants", {}).values())
                     and len(adm.get("invariants", {})) == 3
                     and all(v["gate"]["ok"] for v in adm.get("decode", {}).values()))
    rec["admission"] = adm
    if not adm["ok"]:
        rec["result"] = {"resolved": False, "tier": "not_admitted"}
        return finish(0)
    return _ladder(args, cfg, rec, prior, child, train_rows, factor, finish)


def _ladder(args, cfg, rec, prior, child, train_rows, factor, finish) -> int:
    seeds = np.asarray(rec["seeds_drawn"])
    only = set(args.only.split(",")) if args.only else None

    # 4. ladder + eval (resumable at run granularity: a preempted grading re-probes its new node and
    # re-runs only the runs that did not finish)
    heldout = load_heldout(cfg["heldout_dir"])
    rng = np.random.default_rng(int(seeds[6]))
    tok_bucket = token_buckets(train_rows, child.vocab) if cfg.get("log_angles", True) else None
    runs = dict(prior.get("runs", {})) if prior else {}
    for rung, si in LADDER:
        name = f"{rung}_s{si}"
        if name in runs and "eval" in runs[name] and "failed" not in runs[name]:
            continue
        if only is not None and name not in only:
            continue
        f_r = rec.get("factors", {}).get(rung, factor)
        tr = R.train_run(cfg=child, workdir=args.workdir, name=f"train_{name}", rung=rung, seed=int(seeds[si]),
                         train_tokens=train_rows, budget_s=cfg["budgets_ref_s"][rung] * f_r,
                         compile_cap_s=cfg["compile_cap_s"])
        run = {"node_factor": f_r, "probe_median_step_s": rec["probe"]["median_step_s"],
               "train": {k: tr[k] for k in ("budget_s", "compile_s", "clock_started_by", "exited_early",
                                             "child_returncode", "rows_served", "tokens_served", "requests",
                                             "kill_overshoot_s", "params", "first_request_s", "last_request_s")}}
        if not (tr["params"].get("saved") and tr["params"].get("saved_before_deadline")):
            run["failed"] = "no final parameters saved before the deadline"
        else:
            run["eval"] = eval_run(cfg, child, args.workdir, f"eval_{name}", rung, tr["params"]["path"], heldout,
                                   rng, tok_bucket)
            if not run["eval"]["ok"]:
                run["failed"] = "eval-function checks: " + "; ".join(run["eval"]["problems"])
            elif cfg.get("decode_check", {}).get("enabled") and name in cfg["decode_check"]["post_train_runs"]:
                run["decode"] = decode_run(cfg, child, args.workdir, f"decode_{name}", rung, tr["params"]["path"],
                                           train_rows, f_r, "trained")
                if not run["decode"]["gate"]["ok"]:
                    run["failed"] = "decode check: " + "; ".join(run["decode"]["gate"].get("problems", []))
        runs[name] = run
        rec["runs"] = runs
        with open(os.path.join(args.out, "metrics.partial.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        if "failed" in run:
            rec["result"] = {"resolved": False, "tier": "failed_run", "failed_run": name, "why": run["failed"]}
            return finish(0)

    if only is not None:
        rec["result"] = {"resolved": False, "tier": "calibration_subset", "runs": sorted(only)}
        return finish(0)
    per_rung = {"d512": float(np.mean([runs["d512_s0"]["eval"]["macro_loss"], runs["d512_s1"]["eval"]["macro_loss"]])),
                "d768": runs["d768_s2"]["eval"]["macro_loss"], "d1024": runs["d1024_s3"]["eval"]["macro_loss"]}
    rec["per_rung_macro_loss"] = per_rung
    rec["result"] = gates_and_tier(per_rung, cfg)
    return finish(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deliverable", required=True, help="directory containing recipe/")
    ap.add_argument("--config", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="metrics.partial.json of a preempted attempt")
    ap.add_argument("--only", default=None, help="comma list of runs (e.g. d512_s0) for calibration subsets")
    ap.add_argument("--dev-skip-node-check", action="store_true", help="CPU development only")
    ap.add_argument("--probe-only", type=int, default=0, help="N3: node check then N Start probes, nothing else")
    ap.add_argument("--seeds", default=None, help="calibration only: 8 comma-separated seeds (A/A repeats)")
    ap.add_argument("--timing", default=None, help="with --probe-only: e.g. d768:300,d1024:720 (Start step times)")
    ap.add_argument("--probe-alt", default=None, help="with --probe-only: a second recipe root, probed interleaved")
    return grade(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
