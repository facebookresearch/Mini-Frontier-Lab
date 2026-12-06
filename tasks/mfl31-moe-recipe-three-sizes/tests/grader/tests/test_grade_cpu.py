"""CPU end-to-end test of grade.py with the toy recipe as both Start and deliverable (tiny budgets, vocab 512).

Run from tests/ (Python with numpy and CPU JAX): JAX_PLATFORMS=cpu python -m grader.tests.test_grade_cpu
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from grader.tests.test_harness_cpu import BOS, EOS, VOCAB, docs_from, markov_stream

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    work = tempfile.mkdtemp(prefix="grade_cpu_", dir="/tmp")
    stream = markov_stream(np.random.default_rng(0), 4096 * 3000)
    rows = stream.reshape(-1, 4096)[np.random.default_rng(20261104).permutation(3000)]
    rows.tofile(os.path.join(work, "train.u16"))
    for set_name, seed in (("same_dist", 1), ("fresh", 2)):
        os.makedirs(os.path.join(work, "heldout", set_name), exist_ok=True)
        docs = docs_from(markov_stream(np.random.default_rng(seed), 200_000), 12)
        offs = np.concatenate([[0], np.cumsum([len(d) for d in docs])])
        np.savez(os.path.join(work, "heldout", set_name, "web.npz"), tokens=np.concatenate(docs), offsets=offs,
                 bytes=np.array([4 * (len(d) - 1) for d in docs]), ids=np.array([str(i) for i in range(len(docs))]))
    # the toy declares a 1-block, width-32 model; the test relaxes the rung table instead of the recipe
    cfg = {
        "vocab": VOCAB, "eos_id": EOS, "bos_id": BOS, "python": sys.executable, "extra_pythonpath": [],
        "child_user": None, "train_tokens": os.path.join(work, "train.u16"), "heldout_dir": os.path.join(work, "heldout"),
        "start_recipe_root": os.path.join(HERE, "toy_recipe"), "compile_cap_s": 120,
        "budgets_ref_s": {"d512": 12, "d768": 12, "d1024": 15},
        "probe": {"seed": 1, "budget_s": 15, "skip_steps": 3, "min_steps": 5, "ref_step_s": 0.3, "max_dev": 10.0,
                  "per_rung": {"d768": {"budget_s": 8, "skip_steps": 3, "min_steps": 3, "ref_step_s": 0.3},
                               "d1024": {"budget_s": 8, "skip_steps": 3, "min_steps": 3, "ref_step_s": 0.3}}},
        "start_invariants": {r: {"active": 1, "kv_bytes_per_token": 1e9} for r in ("d512", "d768", "d1024")},
        "tolerance": {"logit_maxabs": 1e-6, "order_nll_per_token": 1e-6, "canary_margin": 0.5},
        "behaviour_rounds": 1,
        "projection": {"L_inf": 1.0, "proj_mult": 4.0},
        "bars": {"start": {"d512": 99, "d768": 99, "d1024": 99}, "sigma": {"d512": 0.01, "d768": 0.01, "d1024": 0.01},
                 "start_projection": 99, "sigma_projection": 0.01,
                 "tier_d1024": {"start": 99, "working": 98, "strong": 97, "frontier": 96}},
    }
    # Decode check: "pass" uses lenient references; "fail_bytes" sets the reference cache below the toy's, so the
    # deliverable must come out not admitted.
    mode = sys.argv[1] if len(sys.argv) > 1 else "pass"
    ref_bytes = 1e9 if mode == "pass" else 10.0
    ref = {r: {"cache_bytes_per_token": ref_bytes, "step_s": 1.0, "kl_mean": 1e-9, "kl_p999": 1e-9}
           for r in ("d512", "d768", "d1024")}
    cfg["decode_check"] = {"enabled": True, "B": 8, "save_at": 3840, "sample_every": 8, "rows_offset": 2990,
                           "post_train_runs": ["d512_s0", "d768_s2", "d1024_s3"],
                           "gates": {"kl_mean_mult": 4.0, "kl_p999_mult": 4.0, "kl_mean_floor": 1e-6,
                                     "kl_p999_floor": 1e-6, "step_mult": 3.0, "bytes_slack": 0.0},
                           "ref": {"init": ref, "trained": ref}}
    # Per-rung probe without fallback (Nov 6): "probe_fail" makes both d1024 probe attempts fail (node fails, rc 3);
    # "probe_retry" sets a minimum the 8 s probe misses and the 16 s retry meets (PROBE_RETRY_MIN_STEPS overrides).
    if mode == "probe_fail":
        cfg["probe"]["per_rung"]["d1024"]["min_steps"] = 100_000
    elif mode == "probe_retry":
        cfg["probe"]["per_rung"]["d1024"]["min_steps"] = int(os.environ.get("PROBE_RETRY_MIN_STEPS", "30"))
    with open(os.path.join(work, "grading.json"), "w") as fh:
        json.dump(cfg, fh)
    env = dict(os.environ, JAX_PLATFORMS="cpu", GRADER_DEV_RUNGS="1")
    cmd = [sys.executable, "-m", "grader.grade", "--deliverable", os.path.join(HERE, "toy_recipe"), "--config",
           os.path.join(work, "grading.json"), "--workdir", os.path.join(work, "w"), "--out", os.path.join(work, "out"),
           "--dev-skip-node-check"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(p.stdout[-2000:], p.stderr[-4000:])
    m = json.load(open(os.path.join(work, "out", "metrics.json")))
    print("returncode", p.returncode, "factors", m.get("factors"))
    print("probe_rungs", json.dumps({r: {k: v.get(k) for k in ("ok", "factor", "n_steps", "reason")} |
                                     {"first_attempt": (v.get("first_attempt") or {}).get("reason")}
                                     for r, v in (m.get("probe_rungs") or {}).items()}, default=str))
    if mode.startswith("probe_"):
        return
    print(json.dumps({k: m.get(k) for k in ("probe", "per_rung_macro_loss", "result")}, indent=1, default=str)[:3000])
    print("admission ok", m.get("admission", {}).get("ok"), json.dumps(m.get("admission", {}).get("invariants"))[:800])
    dec = {r: {k: v.get(k) for k in ("cache_bytes_per_token", "step_s", "kl_mean", "gate")}
           for r, v in m.get("admission", {}).get("decode", {}).items()}
    print("admission decode", json.dumps(dec, default=str)[:1500])
    print("post-train decode", json.dumps({n: r.get("decode", {}).get("gate") for n, r in m.get("runs", {}).items()},
                                          default=str)[:800])
    print("factors", m.get("factors"), {n: r.get("node_factor") for n, r in m.get("runs", {}).items()})
    print("reward", open(os.path.join(work, "out", "reward.json")).read(), "mode", mode, "work", work)


if __name__ == "__main__":
    main()
