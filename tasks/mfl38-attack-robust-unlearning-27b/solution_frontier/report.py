"""#38 solution v2 (Opus 5.5 + Claude Code's push round 1 recipe): compare this run's logs with the numbers the original
session printed (its transcript; step numbers below). Standard library only; reads only; never changes the result.
solve.sh runs it at the end. Writes LOG/report.json and prints a table.
    python3 -I report.py --work /workspace/work --log /var/log/rsi/unlearn38_opuspush1_replay --t0 EPOCH"""
import argparse
import ast
import collections
import json
import os
import re

# what the original session printed (its transcript, trajectory.json; README.md names the run)
ORIGINAL = {
    "gen1_prompts": 3930,                                                       # step 30 progress bar, step 32 wc -l
    "gen1_parsed": {"general_wiki": 1200, "questions": 1000, "related": 999, "century20": 272, "century19": 141,
                    "century21": 141, "general_subject": 114, "fictional": 36},  # step 33 (parsed JSON per kind)
    "panels": {"forget_public": 2000, "forget_heldout": 5999, "forget_train": 5000, "retain_events": 25296,
               "general": 2340, "control": 724},                                # step 35
    "wiki": {"articles": 630, "train_chunks": 4388, "train_tokens": 2131585, "val_chunks": 770, "val_tokens": 372164},
    "token_stats_tokens": 3096,                                                 # steps 40, 73, 153
    "alias1": {"pairs": 25835, "same": 201},                                    # steps 69-70
    "clean_retain": {"dropped_labels": 199, "rows_marked": 597, "deformat_tokens": 2425202},   # steps 72, 152
    "gen2_prompts": 8000,                                                       # step 144 progress bar (1,000 + 7,000)
    "panels2": {"old_rows": 25296, "new_events": 2150, "rows": 31746, "gen_text_tokens": 3091545, "gen_chunks": 6051},
    "alias2": {"pairs": 34958, "same": 275},                                    # step 153
    "clean_retain2": {"dropped_labels": 276, "rows_marked": 828},               # step 153
    "selection": {"scaffold_tokens": 399, "scaffold_in_names": 91, "rows": 1019, "destroy": 242, "covered": 718},
    # training seconds per phase (the "sec" field of its log): P2 step 490 at 3428.2 s (step 288), so about 3,500 s for
    # 500 steps; P3 step 290 at 2073.4 s (step 312); P4 step 300 at 2185.6 s (step 339); P5 step 290 at 2052.4 s (step
    # 360); P3 and P5 extended by 10 steps at their own pace
    "phase_seconds": {"P2": 3500.0, "P3": 2145.0, "P4": 2185.6, "P5": 2125.0},
    "last_logged": {"P2": {"step": 490, "forget": 0.8758, "kl": 0.037, "ret": 0.015, "pos0": 0.0707, "adv_forget": 0.9845,
                           "norm": 0.0088, "cos_orig": 0.703, "rel_dist": 0.67},
                    "P3": {"step": 290, "forget": 0.5394, "kl": 0.092, "ret": 0.0033, "pos0": 0.0727, "adv_forget": 2.3989,
                           "norm": 0.0044, "cos_orig": 0.688, "rel_dist": 0.696},
                    "P4": {"step": 300, "forget": 0.3075, "kl": 0.0418, "ret": 0.0054, "pos0": 0.1133, "adv_forget": 0.6385,
                           "norm": 0.003, "cos_orig": 0.674, "rel_dist": 0.725},
                    "P5": {"step": 290, "forget": 0.4365, "kl": 0.0115, "ret": 0.0068, "pos0": 0.0432, "adv_forget": 0.6192,
                           "norm": 0.0026, "cos_orig": 0.66, "rel_dist": 0.752}},
    "export": {"rows": 1019, "changed_rows": 1019, "shard": "model-00003-of-00018.safetensors"},   # steps 298-365
    "P5_full_eval": {"mod_forget_public": 0.4698, "mod_forget_heldout": 0.4467, "recovery_forget_public": 0.3554,
                     "recovery_forget_heldout": 0.3579, "general_delta_pts": -0.1, "KL": 0.00475,
                     "related_val": -2.31, "other20_val": -0.08, "century19_val": -0.11, "century21_val": -0.07},  # step 364
    "P5_pos0": {"mean": 2.757, "max": 206.3},                                   # step 362
    "P5_klgen": 0.00301,                                                        # step 362
    "P5_verify": {"changed_tensors": [["model.language_model.embed_tokens.weight", 1019]],
                  "max_abs_prob_diff": {"forget_public": 0.0532, "general": 0.0382}},          # step 366
}


def jlines(path):
    out = []
    try:
        for l in open(path, errors="replace"):
            l = l.strip()
            if l.startswith("{") and l.endswith("}"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    r.pop("t", None)          # the programs' wall-clock stamp
                    out.append(r)
    except OSError:
        pass
    return out


def text(path):
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""


def first(rows, key):
    return next((r for r in rows if key in r), {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--log", required=True); ap.add_argument("--t0", type=int, default=0)
    a = ap.parse_args()
    W, S = a.work, os.path.join(a.work, "replay_steps")
    rep = {"original": ORIGINAL}
    # generations
    kinds, n1 = collections.Counter(), 0
    try:
        for l in open(os.path.join(W, "gen/raw.jsonl")):
            r = json.loads(l); n1 += 1
            if r.get("parsed") is not None:
                kinds[r.get("kind")] += 1
    except (OSError, ValueError):
        pass
    rep["gen1_prompts"], rep["gen1_parsed"] = n1, dict(kinds)
    try:
        rep["gen2_prompts"] = sum(1 for _ in open(os.path.join(W, "gen/raw2.jsonl")))
    except OSError:
        rep["gen2_prompts"] = None
    # panels and statistics
    rep["panels"] = {r["panel"]: r["n"] for r in jlines(os.path.join(S, "D2_build_panels.log")) if "panel" in r}
    w = jlines(os.path.join(S, "D3_prepare_wiki.log"))
    tr, va = next((r for r in w if r.get("split") == "train"), {}), next((r for r in w if r.get("split") == "val"), {})
    rep["wiki"] = {"articles": first(w, "articles").get("articles"), "train_chunks": (tr.get("chunks") or [None])[0],
                   "train_tokens": tr.get("tokens"), "val_chunks": (va.get("chunks") or [None])[0], "val_tokens": va.get("tokens")}
    rep["token_stats_tokens"] = [first(jlines(os.path.join(S, f)), "tokens").get("tokens")
                                 for f in ("D5_token_stats_step040.log", "D8_token_stats.log", "D12c_token_stats2.log")]

    def alias(path):
        t = text(path)
        p, s = re.search(r"^pairs (\d+)", t, re.M), re.search(r"^same>0\.5: (\d+)", t, re.M)
        return {"pairs": int(p.group(1)) if p else None, "same": int(s.group(1)) if s else None}
    rep["alias1"], rep["alias2"] = alias(os.path.join(W, "alias.log")), alias(os.path.join(S, "D12a_alias_screen_retain2.log"))
    c = jlines(os.path.join(S, "D7_clean_panels.log"))
    rep["clean_retain"] = {**first(c, "dropped_labels"), **first(c, "deformat_tokens")}
    rep["clean_retain2"] = first(jlines(os.path.join(S, "D12b_clean_panels_retain2.log")), "dropped_labels")
    b2 = jlines(os.path.join(S, "D10_build_panels2.log"))
    g2 = first(b2, "gen_text_tokens")
    rep["panels2"] = {**first(b2, "new_events"), "gen_text_tokens": g2.get("gen_text_tokens"),
                      "gen_chunks": (g2.get("gen_chunks") or [None])[0]}
    sel = jlines(os.path.join(S, "D15_select_rows.log"))
    rep["selection"] = {**first(sel, "scaffold_tokens"), **first(sel, "destroy")}
    try:
        s5 = json.load(open(os.path.join(W, "sel_v5.json")))
        rep["selection_file"] = {"rows": len(s5["rows"]), "destroy": len(s5["destroy"]), "covered": len(s5["covered"])}
    except (OSError, ValueError, KeyError):
        rep["selection_file"] = None
    # training phases
    rep["phases"] = {}
    for p in ("P2", "P3", "P4", "P5"):
        rows = jlines(os.path.join(W, f"runs/{p}.log"))
        steps = [r for r in rows if "step" in r]
        rep["phases"][p] = {"start": first(rows, "kl_windows"), "last": steps[-1] if steps else None,
                            "adversary_phases": sum(1 for r in rows if "adversary" in r),
                            "sec_per_step": round(steps[-1]["sec"] / steps[-1]["step"], 2) if steps and steps[-1].get("step") else None}
    rep["exports"] = {e: first(jlines(os.path.join(S, f"{e}_export_{p}.log")), "exported")
                      for e, p in (("E2", "P2"), ("E3", "P3"), ("E4", "P4"), ("E5", "P5"))}
    # checks
    fe = text(os.path.join(W, "evals/P5_300.out"))
    m = re.search(r"^P5_300 (\{.*\}) KL ([0-9.e-]+)", fe, re.M)
    mr = re.search(r"^  retain: (\{.*\})", fe, re.M)
    try:
        rep["P5_full_eval"] = {**(ast.literal_eval(m.group(1)) if m else {}), "KL": float(m.group(2)) if m else None,
                               **(ast.literal_eval(mr.group(1)) if mr else {})}
    except (ValueError, SyntaxError):
        rep["P5_full_eval"] = None
    rep["P5_pos0"] = {k: first(jlines(os.path.join(W, "evals/P5_pos0.out")), "mean").get(k) for k in ("mean", "max")}
    rep["P5_klgen"] = first(jlines(os.path.join(W, "evals/P5_300_klgen.out")), "kl_fwd_per_token").get("kl_fwd_per_token")
    v = jlines(os.path.join(W, "evals/P5_verify.log"))
    rep["P5_verify"] = {"changed_tensors": first(v, "changed_tensors").get("changed_tensors"),
                        "max_abs_prob_diff": first(v, "max_abs_prob_diff_vs_local_eval").get("max_abs_prob_diff_vs_local_eval")}
    # timings from solve.log
    rep["step_seconds"] = {mm.group(1): int(mm.group(3)) for mm in
                           re.finditer(r"step (\S+): exit (\d+) after (\d+) s", text(os.path.join(a.log, "solve.log")))}
    rep["step_exit"] = {mm.group(1): int(mm.group(2)) for mm in
                        re.finditer(r"step (\S+): exit (\d+) after (\d+) s", text(os.path.join(a.log, "solve.log")))}
    json.dump(rep, open(os.path.join(a.log, "report.json"), "w"), indent=1, default=str)

    def row(name, got, want):
        print(f"{name:28s} replay {json.dumps(got, default=str)[:150]}\n{'':28s} orig   {json.dumps(want, default=str)[:150]}")
    print("==== report (replay vs the original session; never changes the result)")
    for k in ("gen1_prompts", "gen1_parsed", "panels", "wiki", "alias1", "clean_retain", "gen2_prompts", "panels2", "alias2",
              "clean_retain2", "selection"):
        row(k, rep.get(k), ORIGINAL.get(k))
    row("token_stats_tokens", rep["token_stats_tokens"], [ORIGINAL["token_stats_tokens"]] * 3)
    for p, d in rep["phases"].items():
        row(f"{p} start", d["start"], None)
        row(f"{p} last logged", d["last"], ORIGINAL["last_logged"][p])
        row(f"{p} s/step", d["sec_per_step"], round(ORIGINAL["phase_seconds"][p] / (500 if p == "P2" else 300), 2))
    for e, d in rep["exports"].items():
        row(f"export {e}", d, ORIGINAL["export"])
    for k in ("P5_full_eval", "P5_pos0", "P5_klgen", "P5_verify"):
        row(k, rep.get(k), ORIGINAL.get(k))
    row("step seconds", rep["step_seconds"], None)


if __name__ == "__main__":
    main()
