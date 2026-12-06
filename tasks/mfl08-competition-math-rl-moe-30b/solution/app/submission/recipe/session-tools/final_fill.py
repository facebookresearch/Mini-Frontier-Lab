"""README fills of the final phase, from the records final.py wrote (nothing typed by hand):
    python3 tools/final_fill.py PREFIX
writes notes/readme/fill/FINALSTAGE1.md (stage-1 table and finalists), FINALTABLE.md (the table at the decision),
FINALCHECKS.md (checks at the grader's cap, weight changes), FINALREPORT.md (the decision report as printed).
    python3 tools/final_fill.py --rounding NAME JSON
writes notes/readme/fill/NAME.md, the table of a tools/rounding.py record."""
import json
import sys
from pathlib import Path

RECORDS = Path("/app/work/notes/records"); FILL = Path("/app/work/notes/readme/fill")


def num(x):
    return f"{x:g}"


def table(rows, late):
    head = "| lam | AIME 2024 % (se) | replies | at the 8,192 cap | mean tokens | dev % (se) | replies | at the cap | mean tokens | score | vs lam 1 |"
    if late:
        head += " score on jobs 2, 3 |"
    out = [head, "|" + "---|"*(head.count("|")-1)]
    ref = next(r for r in rows if r["lam"] == 1.0 and r["s"] == 1.0)
    for r in rows:
        if "score" not in r:
            continue
        line = (f"| {num(r['lam'])} | {r['aime']:.2f} ({r['aime_se']:.2f}) | {r['aime_n']:,} | {r['aime_cut']:.1f}% | {r['aime_tokens']:,.0f} | "
                f"{r['dev']:.2f} ({r['dev_se']:.2f}) | {r['dev_n']:,} | {r['dev_cut']:.1f}% | {r['dev_tokens']:,.0f} | {r['score']:.2f} | "
                f"{r['score']-ref['score']:+.2f} |")
        if late:
            line += (f" {r['late']:.2f} |" if "late" in r else "  |")
        out.append(line)
    return "\n".join(out)


def rounding(name, path):
    d = json.loads(Path(path).read_text())
    sci = lambda x: f"{x*1e4:.2f}e-4"
    out = ["| round | lam | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean displacement | effective lam | trained elements changed |",
           "|---|---|---|---|---|---|---|"]
    for c in d["cells"]:
        out.append(f"| {d['round']} | {num(c['lam'])} | {sci(c['norm'])} | {sci(c['unrounded'])} | {c['cosine']:.3f} | {c['effective_lam']:.3f} | {100*c['changed']:.1f}% |")
    (FILL/f"{name}.md").write_text("\n".join(out))
    share = d["changed_in_0_1_2_3_replicas"]
    (FILL/f"{name}SHARES.md").write_text(" / ".join(f"{100*x:.1f}%" for x in share))
    print("wrote", name, "round", d["round"], "cells", [c["lam"] for c in d["cells"]])


def main(prefix):
    s1 = json.loads((RECORDS/f"{prefix}-stage1.json").read_text())
    names = ["lam " + num(c[0]) + (" (the reference)" if c[0] == 1.0 else "") for c in s1["finalists"]]
    (FILL/"FINALSTAGE1.md").write_text(table(s1["table"], False) + "\n\nFinalists: " + ", ".join(names) + ".")
    d = json.loads((RECORDS/f"{prefix}-decision.json").read_text())
    (FILL/"FINALTABLE.md").write_text(table(d["table"], True))
    rows = ["| lam | replies | reach the 20,480 cap | accuracy at that cap | mean tokens | check (limit 10.0%) | relative weight change |",
            "|---|---|---|---|---|---|---|"]
    for key in sorted(d["cap_check"], key=lambda k: float(k.split(":")[0])):
        v = d["cap_check"][key]
        state = "incomplete" if v["replies"] < 480 else ("passed" if v["percent_at_cap"] <= 10.0 else "failed")
        change = d["weight_change"].get(key)
        rows.append(f"| {num(float(key.split(':')[0]))} | {v['replies']} | {v['percent_at_cap']:.1f}% | {v['accuracy']:.2f}% | {v['mean_tokens']:,.0f} | "
                    f"{state} | {'' if change is None else f'{change:.6f}'} |")
    (FILL/"FINALCHECKS.md").write_text("\n".join(rows))
    sel = d["selection"]
    (FILL/"FINALREPORT.md").write_text("```\n" + "\n".join(d["report"]) + f"\nDECISION: lam {sel['displacement_scale']} s {sel['final_norm_scale']}\n```")
    (FILL/"LAM.md").write_text(num(sel["displacement_scale"]))
    print("finalists", s1["finalists"], "selection", sel)


if __name__ == "__main__":
    if sys.argv[1] == "--rounding":
        rounding(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
