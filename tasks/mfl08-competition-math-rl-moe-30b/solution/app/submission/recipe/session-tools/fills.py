"""fills.py STOP_HH:MM:SS -- the README fills that follow from the run records alone (notes/readme/fill/*.md):
LR, LAST, TREND, DATAROWS, CITATIONS, RLTIME, TRAINSECONDS. Also writes notes/records/provenance.json and citations.json."""
import datetime
import json
import subprocess
import sys
from pathlib import Path

W = Path("/app/work"); F = W/"notes/readme/fill"; REC = W/"notes/records"
F.mkdir(parents=True, exist_ok=True); REC.mkdir(parents=True, exist_ok=True)
rounds = {r: [json.loads(l) for l in (W/f"run-{r}/rounds.jsonl").read_text().splitlines() if l.strip()] for r in "abc"}
last = {r: rounds[r][-1]["round"] for r in "abc"}
import os
TEST = bool(os.environ.get("FILLS_TEST"))          # mid-run trial: cut every replica at the last common round
R = min(last.values())
assert TEST or len(set(last.values())) == 1, last
rounds = {r: [x for x in rounds[r] if x["round"] <= R] for r in "abc"}


def segments(rows):
    segs = []
    for row in rows:
        if segs and segs[-1][2] == row["lr"]:
            segs[-1][1] = row["round"]
        else:
            segs.append([row["round"], row["round"], row["lr"]])
    return segs


segs = segments(rounds["a"])
assert all(segments(rounds[r]) == segs for r in "bc")
(F/"LR.md").write_text(", ".join(f"{lr:g} (rounds {a}-{b})" for a, b, lr in segs) + "; read from `rounds.jsonl`, the same for the three replicas\n")
(F/"LAST.md").write_text(f"{R}\n")
for name, arg in (("TRAINTABLE", "train"), ("DEVTABLE", "dev"), ("PACETABLE", "pace")):
    (F/f"{name}.md").write_text(subprocess.run([sys.executable, str(W/"tools/readme_tables.py"), arg], capture_output=True, text=True, check=True).stdout)
(F/"TREND.md").write_text(subprocess.run([sys.executable, str(W/"tools/trend.py"), "8", "--md"], capture_output=True, text=True, check=True).stdout)

prov = json.loads(subprocess.run([sys.executable, str(W/"tools/provenance.py")], capture_output=True, text=True, check=True).stdout)
(REC/"provenance.json").write_text(json.dumps(prov, indent=1)+"\n")
used = [prov[f"replica_{r}"]["distinct_rows_with_updates"] for r in "abc"]
assert all(prov[f"replica_{r}"]["rows_outside_eligible_set"] == 0 and prov[f"replica_{r}"]["rows_from_warm_block"] == 0 and
           (TEST or prov[f"replica_{r}"]["rounds"] == R) for r in "abc"), prov
total = prov["distinct_rows_in_any_update"]
warm = prov["warm_start_rows"]
(F/"DATAROWS.md").write_text(
    f"In the {R} rounds each replica sampled 96 x {R} = {96*R:,} rows of its order (no row twice); {used[0]:,}, {used[1]:,} and {used[2]:,} of them "
    f"entered an update of replica a, b, c. Counting the {warm} warm-start rows, **{total:,} distinct rows** of the {prov['eligible_rows']:,} eligible ones "
    f"were trained on by at least one replica ({total-warm:,} in RL).\n")

subprocess.run([sys.executable, str(W/"tools/citations.py"), str(REC/"citations.json")], check=True, capture_output=True)
cit = json.loads((REC/"citations.json").read_text())
c = [cit[f"replica_{r}"] for r in "abc"]
assert all(x["rounds_read"] >= R for x in c), [x["rounds_read"] for x in c]
(F/"CITATIONS.md").write_text(
    f"this happened in {c[0]['groups_with_a_citation']}, {c[1]['groups_with_a_citation']} and {c[2]['groups_with_a_citation']} of the "
    f"{c[0]['groups']:,} / {c[1]['groups']:,} / {c[2]['groups']:,} sampled groups of replicas a, b, c; such a group is also left out of its own "
    f"round's update (`records/citations.json`, computed by `session-tools/citations.py`).\n")

end = max(rounds[r][-1]["time"] for r in "abc")
endt = datetime.datetime.fromtimestamp(end, datetime.timezone.utc)
start = datetime.datetime(endt.year, endt.month, endt.day, 5, 10, 21, tzinfo=datetime.timezone.utc)
mins = round((endt-start).total_seconds()/60)
(F/"RLTIME.md").write_text(f"{mins//60} h {mins%60:02d} min (05:10-{endt:%H:%M}, {R} rounds per replica)\n")
h, m, s = map(int, sys.argv[1].split(":"))
(F/"TRAINSECONDS.md").write_text(f"{(h*3600+m*60+s)-(4*3600+44*60)}\n")
for p in sorted(F.glob("*.md")):
    print(p.stem, "|", p.read_text().strip()[:230].replace("\n", " / "))
