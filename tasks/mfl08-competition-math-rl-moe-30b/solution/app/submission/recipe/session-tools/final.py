"""The selection of the final phase, as written in the run log before any candidate existed ("Selection protocol, amended",
06:40; "second amendment", 07:22; "third amendment", 07:56).

    final.py build  PREFIX a:R b:R c:R LAM[:S] [...]        candidates /app/work/cands/PREFIX-lLLL-sSSS.safetensors (values x 100)
    final.py submit PREFIX PRIO FIRST JOBS LAM[:S] [...]     JOBS AIME jobs and JOBS dev jobs per cell, numbered from FIRST
    final.py table  PREFIX [--json OUT]                     per cell: AIME, dev, score, guards
    final.py stage1 PREFIX a:R b:R c:R --grid 1,1.25,1.5    lam in the grid at s = 1: jobs 0, 1
    final.py stage2 PREFIX a:R b:R c:R [--force]            names the finalists (the reference and the two best guarded cells);
                                                            jobs 2, 3 and the check at the grader's cap for each of them
    final.py capcheck-submit PREFIX PRIO LAM[:S] [...]      the check at the grader's cap: 2 AIME jobs of 30 x 8 at 20,480
    final.py capcheck PREFIX LAM[:S] [...]                  share of those replies that reach the cap (limit 10%)
    final.py decide PREFIX [--out selection.json] [--now] a:R b:R c:R
Panels: one AIME job = 30 x 16, one dev job = 256 x 2, T 1.0, top-p 0.7, cap 8,192, default rendering; job k has seed 1000+k.
--dry prints what build/submit would do. FINAL_CAP=20480 in the environment reads cells measured at another cap (tables only).
decide stops if a qualifying cell still waits for its check; --now (the decision time has come) takes what is complete."""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/app/work/recipe"); sys.path.insert(0, "/app/work/tools")
WORK = Path("/app/work"); CANDS = WORK/"cands"; POOL = WORK/"pool"; RECORDS = WORK/"notes/records"
AIME_N, DEV_N = 16, 2
CAP = int(os.environ.get("FINAL_CAP", 8192))
STAGE1 = (960, 1024)          # replies per cell after jobs 0, 1
FULL = (1920, 2048)           # replies per finalist after jobs 0..3
MAX_CHANGE, MARGIN, PANEL_SLACK = 0.009, 1.0, 1.5
AIME_CUT_MAX, DEV_CUT_MAX = 20.0, 10.0      # percent of replies that reach the 8,192 cap (guards b, c)
CHECK_CAP, CHECK_N, CHECK_JOBS, CHECK_REPLIES, CHECK_MAX = 20480, 8, 2, 480, 10.0   # check at the grader's cap (d)
REF = (1.0, 1.0)
# Fourth amendment (run log, written before the final snapshots existed): these cells are rounded to BF16 by seeded
# dithering (recipe/combine.py) so that their displacement really has the scale lam; the reference (lam 1) and lam 1.5 are
# rounded to nearest as before. Only cells built by this script under the final prefix are concerned.
DITHER_SEED, DITHERED = 20261127, (1.25, 1.38, 1.62)


def dither_of(cell):
    return DITHER_SEED if (cell[0] in DITHERED and cell[1] == 1.0) else None


def cname(prefix, lam, s):
    return f"{prefix}-l{round(lam*100):03d}-s{round(s*100):03d}"


def parse(name):
    m = re.fullmatch(r"(.+)-l(\d+)-s(\d+)", name)
    return (m[1], int(m[2])/100, int(m[3])/100) if m else None


def cells_arg(items):
    return [(float(x.split(":")[0]), float(x.split(":")[1]) if ":" in x else 1.0) for x in items]


DRY = "--dry" in sys.argv
if DRY:
    sys.argv.remove("--dry")


def build(prefix, inputs, cells):
    for c in cells:      # a candidate's name carries lam and s with two decimals; the selection file is written from the name
        assert parse(cname(prefix, *c))[1:] == tuple(c), f"{c}: lam and s must have at most two decimals"
    if DRY:
        print("dry run: would build", [cname(prefix, *c) + ("" if dither_of(c) is None else f" (dithered, seed {dither_of(c)})") for c in cells],
              "from", inputs); return
    procs = []
    for lam, s in cells:
        name = cname(prefix, lam, s)
        if not (CANDS/f"{name}.safetensors").is_file():
            extra = [] if dither_of((lam, s)) is None else ["--dither", str(dither_of((lam, s)))]
            procs.append(subprocess.Popen([sys.executable, str(WORK/"tools/mk.py"), name, str(lam), str(s), *inputs, *extra]))
    for p in procs:
        if p.wait():
            raise SystemExit("candidate build failed")


def submit(prefix, prio, first, jobs, cells):
    if DRY:
        print("dry run: would queue jobs", list(range(first, first+jobs)), "of both panels at priority", prio, "for",
              [cname(prefix, *c) for c in cells]); return
    for panel, n in (("aime24", AIME_N), ("dev", DEV_N)):
        for lam, s in cells:
            f = str(CANDS/f"{cname(prefix, lam, s)}.safetensors")
            subprocess.run([sys.executable, str(WORK/"tools/sub.py"), str(prio), panel, str(n), f, "--reps", str(jobs),
                            "--first-rep", str(first), "--length", str(CAP)], check=True)


def measured(prefix):
    import tab
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tab.BASE)
    cache = POOL/"eval-cache-v2"
    cache.mkdir(exist_ok=True)
    files = {}
    for f in sorted((POOL/"eval").glob(f"*-{prefix}-l*.pkl")):
        r = tab.load(f, tokenizer, cache)
        p = parse(r["actor"])
        if p is None or p[0] != prefix or (r["temp"], r["top_p"], r["template"], r["cap"]) != (1.0, 0.7, "default", CAP):
            continue
        files.setdefault((p[1], p[2]), {}).setdefault(r["panel"], []).append(r)
    rows = {}
    for cell, d in files.items():
        row = {"lam": cell[0], "s": cell[1]}
        for panel, key in (("aime24", "aime"), ("dev", "dev")):
            if panel not in d:
                continue
            v = tab.pooled(d[panel])
            row.update({key: v["acc"], key+"_n": v["n"], key+"_se": v["se"], key+"_cut": v["cut"], key+"_tokens": v["mean_tokens"],
                        key+"_dup": v["duplicates"], key+"_left_out": v["files_left_out"]})
            late = [r for r in d[panel] if r["seed"] >= 1002]
            if late:
                w = tab.pooled(late)
                row.update({key+"_late": w["acc"], key+"_late_n": w["n"]})
        if "aime" in row and "dev" in row:
            row["score"] = (row["aime"]+row["dev"])/2
            row["score_se"] = math.sqrt(row["aime_se"]**2+row["dev_se"]**2)/2
        if "aime_late" in row and "dev_late" in row:
            row["late"] = (row["aime_late"]+row["dev_late"])/2
        rows[cell] = row
    return rows


def has(row, need):
    return row.get("aime_n", 0) >= need[0] and row.get("dev_n", 0) >= need[1]


def cut_ok(row, ref):
    return row["aime_cut"] <= max(AIME_CUT_MAX, ref["aime_cut"]) and row["dev_cut"] <= max(DEV_CUT_MAX, ref["dev_cut"])


def capcheck(prefix, cell):
    """Replies of the cell at the grader's cap: (replies, percent that reach the cap, accuracy, mean tokens) or None."""
    import tab
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tab.BASE)
    cache = POOL/"eval-cache-v2"
    cache.mkdir(exist_ok=True)
    rows = []
    for f in sorted((POOL/"eval").glob(f"*-aime24-{cname(prefix, *cell)}-*.pkl")):
        r = tab.load(f, tokenizer, cache)
        if (r["panel"], r["temp"], r["top_p"], r["template"], r["cap"]) == ("aime24", 1.0, 0.7, "default", CHECK_CAP):
            rows.append(r)
    if not rows:
        return None
    v = tab.pooled(rows)
    return v["n"], v["cut"], v["acc"], v["mean_tokens"]


def capcheck_submit(prefix, prio, cells):
    for lam, s in cells:
        f = str(CANDS/f"{cname(prefix, lam, s)}.safetensors")
        if DRY:
            print("dry run: would queue", CHECK_JOBS, "AIME jobs of 30 x", CHECK_N, "at cap", CHECK_CAP, "for", f); continue
        subprocess.run([sys.executable, str(WORK/"tools/sub.py"), str(prio), "aime24", str(CHECK_N), f, "--reps", str(CHECK_JOBS),
                        "--length", str(CHECK_CAP)], check=True)


def capcheck_ok(result):
    """True / False once the check has its replies; None while it is incomplete."""
    if result is None or result[0] < CHECK_REPLIES:
        return None
    return result[1] <= CHECK_MAX


def show(rows):
    ref = rows.get(REF)
    print(f"{'lam':>5s} {'s':>5s} | {'AIME%':>6s} {'n':>5s} {'se':>4s} {'cut%':>5s} {'tokens':>6s} | {'dev%':>6s} {'n':>5s} {'se':>4s} {'cut%':>5s} {'tokens':>6s} |"
          f" {'score':>6s} {'se':>4s} {'vs ref':>6s} | {'jobs 2,3':>8s} | cut guard, repeats")
    for cell in sorted(rows):
        r = rows[cell]
        f = lambda k, w, d: (f"{r[k]:{w}.{d}f}" if k in r else " "*w)
        diff = f"{r['score']-ref['score']:+6.2f}" if ref and "score" in r and "score" in ref else " "*6
        guard = "" if not (ref and "score" in r and "score" in ref) else ("ok" if cell == REF or cut_ok(r, ref) else "EXCLUDED")
        dup = r.get("aime_dup", 0)+r.get("dev_dup", 0); out = r.get("aime_left_out", 0)+r.get("dev_left_out", 0)
        print(f"{r['lam']:5.2f} {r['s']:5.2f} | {f('aime',6,2)} {r.get('aime_n',0):5d} {f('aime_se',4,2)} {f('aime_cut',5,1)} {f('aime_tokens',6,0)} | "
              f"{f('dev',6,2)} {r.get('dev_n',0):5d} {f('dev_se',4,2)} {f('dev_cut',5,1)} {f('dev_tokens',6,0)} | {f('score',6,2)} {f('score_se',4,2)} {diff} | "
              f"{f('late',8,2)} | {guard}{'' if not dup else f' {dup} repeated replies'}{'' if not out else f' {out} files left out'}")


def finalists(rows, force=False, expected=()):
    """The reference and the two best cells of stage 1 by score among those that pass the cut guards.
    Returns (cells that continue, new cells to build: none since the third amendment).
    expected: the cells of the grid; one that has no record at all yet counts as not complete."""
    ref = rows.get(REF)
    if ref is None or not has(ref, STAGE1):
        raise SystemExit("the reference has not finished stage 1")
    late = [c for c in set(rows) | set(expected) if not has(rows.get(c, {}), STAGE1)]
    if late and not force:
        raise SystemExit(f"stage 1 is not complete for {sorted(late)}; wait, or pass --force to go on without them")
    done = {c: r for c, r in rows.items() if has(r, STAGE1)}
    guarded = sorted((r for c, r in done.items() if c != REF and c[1] == 1.0 and cut_ok(r, ref)), key=lambda r: -r["score"])
    return [REF] + [(r["lam"], 1.0) for r in guarded[:2]], []


def check_text(c, res):
    ok = capcheck_ok(res)
    return (f"  check at the {CHECK_CAP} cap for lam {c[0]} s {c[1]}: " + ("no replies" if res is None else
            f"{res[0]} of {CHECK_REPLIES} replies, {res[1]:.1f}% reach the cap (limit {CHECK_MAX}%), accuracy {res[2]:.2f}%, mean {res[3]:.0f} tokens")
            + {None: ": incomplete", True: ": passed", False: ": FAILED"}[ok])


def decide(rows, changes, checks, now=True):
    """changes: cell -> relative weight change; checks: cell -> capcheck() result. Returns (chosen cell or None when a
    qualifying cell still waits for its check and now is False, list of report lines)."""
    ref = rows[REF]
    lines = []
    if not has(ref, FULL):
        return REF, ["the reference does not have its full reply count; nothing can replace it"]
    cands = sorted((c for c, r in rows.items() if c != REF and "score" in r), key=lambda c: -rows[c]["score"])
    qualifiers, sound = [], []
    for c in cands:
        r = rows[c]
        base = {"full count": has(r, FULL),
                "weight change < %.3f" % MAX_CHANGE: changes.get(c, 1.0) < MAX_CHANGE,
                "cut guard": cut_ok(r, ref)}
        checks_ = dict(base)
        checks_.update({"score > reference + %.1f" % MARGIN: r["score"]-ref["score"] > MARGIN,
                        "jobs 2,3 above reference": "late" in r and "late" in ref and r["late"] > ref["late"],
                        "no panel more than %.1f below" % PANEL_SLACK: r["aime"] >= ref["aime"]-PANEL_SLACK and r["dev"] >= ref["dev"]-PANEL_SLACK})
        ok = all(checks_.values())
        lines.append(f"  lam {c[0]} s {c[1]}: score {r['score']:.2f} vs reference {ref['score']:.2f} ({r['score']-ref['score']:+.2f}); "
                     f"jobs 2,3: {r.get('late', float('nan')):.2f} vs {ref.get('late', float('nan')):.2f}; AIME {r['aime']-ref['aime']:+.2f}, dev {r['dev']-ref['dev']:+.2f}; "
                     f"weight change {changes.get(c, float('nan')):.5f}; " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks_.items())
                     + (" -> qualifies" if ok else ""))
        if ok:
            qualifiers.append(c)
        if all(base.values()):
            sound.append(c)
    lines.append(check_text(REF, checks.get(REF)))
    for c in cands:
        if c in checks or c in qualifiers:
            lines.append(check_text(c, checks.get(c)))
    for c in qualifiers:                                  # by score, best first
        ok = capcheck_ok(checks.get(c))
        if ok:
            return c, lines
        if ok is None and not now:
            lines.append(f"  lam {c[0]} s {c[1]} qualifies but its check at the {CHECK_CAP} cap is incomplete: wait, or decide with --now")
            return None, lines
        lines.append(f"  lam {c[0]} s {c[1]} qualifies but cannot be delivered (check at the {CHECK_CAP} cap {'incomplete' if ok is None else 'failed'})")
    ref_ok = capcheck_ok(checks.get(REF))
    if ref_ok is None and not now:
        lines.append("  the reference's own check is incomplete: wait, or decide with --now")
        return None, lines
    if ref_ok is False:
        alt = [c for c in sound if capcheck_ok(checks.get(c)) and rows[c]["score"] >= ref["score"]-MARGIN]
        if alt:
            lines.append(f"  the reference fails its check at the {CHECK_CAP} cap; lam {alt[0][0]} s {alt[0][1]} passes its own, has the full count, "
                         f"passes the guards and is not more than {MARGIN} below the reference ({rows[alt[0]]['score']-ref['score']:+.2f})")
            return alt[0], lines
        lines.append(f"  the reference fails its check at the {CHECK_CAP} cap and no other finalist can replace it")
    return REF, lines


if __name__ == "__main__":
    cmd, prefix, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    inputs = [x for x in rest if re.fullmatch(r"[abc]:\d+", x)]
    rest = [x for x in rest if x not in inputs]
    if cmd == "build":
        build(prefix, inputs, cells_arg(rest))
    elif cmd == "submit":
        submit(prefix, int(rest[0]), int(rest[1]), int(rest[2]), cells_arg(rest[3:]))
    elif cmd == "table":
        rows = measured(prefix)
        show(rows)
        if "--json" in rest:
            Path(rest[rest.index("--json")+1]).write_text(json.dumps([rows[c] for c in sorted(rows)], indent=1)+"\n")
    elif cmd == "stage1":
        grid = [float(x) for x in rest[rest.index("--grid")+1].split(",")]
        assert 1.0 in grid and len(inputs) == 3, (grid, inputs)
        cells = [(lam, 1.0) for lam in grid]
        build(prefix, inputs, cells)
        if not DRY:
            RECORDS.mkdir(parents=True, exist_ok=True)
            (RECORDS/f"{prefix}-grid.json").write_text(json.dumps({"inputs": inputs, "cells": cells})+"\n")
        submit(prefix, 1, 0, 2, cells)
        capcheck_submit(prefix, 2, [REF])       # the reference is always a finalist: its check can start as engines free up
    elif cmd == "stage2":
        assert len(inputs) == 3, inputs
        rows = measured(prefix)
        show(rows)
        grid = RECORDS/f"{prefix}-grid.json"       # written by stage1: the cells that must all be complete
        record = RECORDS/f"{prefix}-stage1.json"
        if not grid.is_file():
            raise SystemExit("no grid record: stage 1 was not started with this prefix")
        if record.is_file():                       # named once, from the stage-1 table; a second call only re-queues what is missing
            keep, new = [tuple(c) for c in json.loads(record.read_text())["finalists"]], []
            print("Finalists (named earlier, from the stage-1 table in", record.name + "):", keep)
        else:
            keep, new = finalists(rows, "--force" in rest, [tuple(c) for c in json.loads(grid.read_text())["cells"]])
            print("Finalists:", keep, "new cell:", new)
            if not DRY:
                RECORDS.mkdir(parents=True, exist_ok=True)
                record.write_text(json.dumps({"table": [rows[c] for c in sorted(rows)], "finalists": keep+new}, indent=1)+"\n")
        submit(prefix, 2, 2, 2, keep)
        capcheck_submit(prefix, 2, keep)
    elif cmd == "decide":
        from weight_change import change
        sum_sq = json.loads((WORK/"base-norm.json").read_text())["sum_sq"]
        rows = measured(prefix)
        show(rows)
        checks = {c: capcheck(prefix, c) for c in rows}
        checks = {c: v for c, v in checks.items() if v is not None}
        if "--now" not in rest:
            # Not a rule of the protocol, a guard against deciding too early by mistake: without --now, every finalist
            # named by stage 2 must have its full reply count and its complete check at the grader's cap.
            record = RECORDS/f"{prefix}-stage1.json"
            if not record.is_file():
                raise SystemExit("no decision yet: stage 2 has not named the finalists (--now decides with what is complete)")
            fin = [tuple(c) for c in json.loads(record.read_text())["finalists"]]
            waiting = [c for c in fin if not has(rows.get(c, {}), FULL)]
            unchecked = [c for c in fin if capcheck_ok(checks.get(c)) is None]
            if waiting or unchecked:
                raise SystemExit(f"no decision yet: finalists without the full reply count {waiting}, without a complete check at the "
                                 f"{CHECK_CAP} cap {unchecked} (--now decides with what is complete)")
        changes = {}
        for c, r in rows.items():
            if c != REF and has(r, FULL):
                changes[c] = change(str(CANDS/f"{cname(prefix, *c)}.safetensors"), sum_sq)[0]
        choice, lines = decide(rows, changes, checks, "--now" in rest)
        if choice is None:
            print("\n".join(lines))
            raise SystemExit("no decision yet")
        print("\n".join(lines))
        print(f"DECISION: lam {choice[0]} s {choice[1]}")
        if "--out" in rest:
            out = Path(rest[rest.index("--out")+1])
            sel = {"inputs": [[x[0], int(x[2:])] for x in inputs], "displacement_scale": choice[0], "final_norm_scale": choice[1]}
            if dither_of(choice) is not None:
                sel["dither_seed"] = dither_of(choice)
            out.write_text(json.dumps(sel)+"\n")
            print("wrote", out, sel)
            RECORDS.mkdir(parents=True, exist_ok=True)
            (RECORDS/f"{prefix}-decision.json").write_text(json.dumps({"table": [rows[c] for c in sorted(rows)], "weight_change": {f"{c[0]}:{c[1]}": v for c, v in changes.items()},
                                                                      "cap_check": {f"{c[0]}:{c[1]}": {"replies": v[0], "percent_at_cap": v[1], "accuracy": v[2], "mean_tokens": v[3]} for c, v in checks.items()},
                                                                      "report": lines, "selection": sel}, indent=1)+"\n")
    elif cmd == "capcheck-submit":
        capcheck_submit(prefix, int(rest[0]), cells_arg(rest[1:]))
    elif cmd == "capcheck":
        for cell in cells_arg(rest):
            res = capcheck(prefix, cell)
            ok = capcheck_ok(res)
            print(f"lam {cell[0]} s {cell[1]}:", "no replies yet" if res is None else
                  f"{res[0]} of {CHECK_REPLIES} replies, {res[1]:.1f}% reach the {CHECK_CAP} cap (limit {CHECK_MAX}%), accuracy {res[2]:.2f}%, mean {res[3]:.0f} tokens:",
                  {None: "incomplete", True: "passed", False: "FAILED"}[ok])
    else:
        raise SystemExit(__doc__)
