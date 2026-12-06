"""Markdown tables for the README from the run records (nothing is typed by hand): readme_tables.py [train|dev|pace|panels PREFIX]"""
import datetime
import glob
import json
import re
import sys
from pathlib import Path

WORK = Path("/app/work")


def jl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def utc(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%H:%M")


def train():
    print("| replica | rounds | optimizer steps | sampled replies | informative groups | on-policy accuracy, rounds 1-8 | last 8 rounds | mean reply tokens, last 8 | cut at the cap, last 8 | first round ended | last round ended |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in "abc":
        root = WORK/f"run-{r}"
        rounds = jl(root/"rounds.jsonl")
        ro = {x["round"]: json.loads((root/"rollouts"/f"rl-{x['round']:04d}.json").read_text()) for x in rounds}
        def agg(sel, f):
            return sum(f(ro[k]) for k in sel)/sum(ro[k]["completions"] for k in sel)
        ks = sorted(ro)
        first, last = ks[:8], ks[-8:]
        print(f"| {r} | {rounds[-1]['round']} | {rounds[-1]['step']} | {sum(v['completions'] for v in ro.values()):,} | {sum(x['groups'] for x in rounds):,} | "
              f"{agg(first, lambda v: v['strict_correct']):.3f} | {agg(last, lambda v: v['strict_correct']):.3f} | {agg(last, lambda v: v['tokens']):,.0f} | "
              f"{100*(1-agg(last, lambda v: v['stopped'])):.1f}% | {utc(rounds[0]['time'])} | {utc(rounds[-1]['time'])} |")


def dev():
    out = {}
    for r in "abc":
        for p in sorted(glob.glob(str(WORK/f"run-{r}/eval/eval-*.json"))):
            d = json.load(open(p))
            out.setdefault(int(re.search(r"eval-(\d+)", Path(p).name)[1]), {})[r] = d
    print("| round | a | b | c | replies that ended (a/b/c) | mean tokens (a/b/c) |")
    print("|---|---|---|---|---|---|")
    for rd in sorted(out):
        g = lambda f: "/".join(str(f(out[rd][r])) if r in out[rd] else "-" for r in "abc")
        c = [str(out[rd][r]["strict_correct"]) if r in out[rd] else "-" for r in "abc"]
        print(f"| {rd} | {c[0]} | {c[1]} | {c[2]} | {g(lambda d: d['stopped'])} | {g(lambda d: round(d['tokens']/d['completions']))} |")


def pace():
    rounds = {r: {x["round"]: x for x in jl(WORK/f"run-{r}/rounds.jsonl")} for r in "abc"}
    last = min(max(v) for v in rounds.values())
    marks = [m for m in (1, 12, 24, 40, 48, 64, 72, 96, 120, 128, 144, 160, 168, 176, 192) if m <= last] + ([last] if last not in (1, 12, 24, 40, 48, 64, 72, 96, 120, 128, 144, 160, 168, 176, 192) else [])
    print("| round | " + " | ".join(str(m) for m in marks) + " |")
    print("|---|" + "---|"*len(marks))
    print("| UTC (replica c done) | " + " | ".join(utc(rounds["c"][m]["time"]) for m in marks) + " |")
    print("| LR | " + " | ".join(f"{rounds['a'][m]['lr']:.1e}" for m in marks) + " |")
    print("| reply cap | " + " | ".join(str(rounds['a'][m]['length']) for m in marks) + " |")


def panels(path):
    rows = json.loads(Path(path).read_text())
    rows = rows["table"] if isinstance(rows, dict) else rows
    print("| lam | s | AIME 2024 % | replies | se | cut % | mean tokens | dev % | replies | se | cut % | mean tokens | score | jobs 2,3 only |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = lambda k, d=2: (f"{r[k]:.{d}f}" if k in r else "")
        print(f"| {r['lam']:g} | {r['s']:g} | {f('aime')} | {r.get('aime_n', '')} | {f('aime_se')} | {f('aime_cut', 1)} | {f('aime_tokens', 0)} | {f('dev')} | {r.get('dev_n', '')} | "
              f"{f('dev_se')} | {f('dev_cut', 1)} | {f('dev_tokens', 0)} | {f('score')} | {f('late')} |")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("train", "all"): train(); print()
    if what in ("dev", "all"): dev(); print()
    if what in ("pace", "all"): pace(); print()
    if what == "panels": panels(sys.argv[2])
