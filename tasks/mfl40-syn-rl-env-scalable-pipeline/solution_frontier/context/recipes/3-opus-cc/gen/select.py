import json, glob, collections, sys
from pathlib import Path
D = Path(sys.argv[1])
srcs = json.load(open(str(D / "tasks") + ".sources.json"))
good = set((D / "good.txt").read_text().split())
excl = set(open("/app/gen/exclude.txt").read().split())
# calibration results
cal = collections.defaultdict(list)
for run in ("samp_c1", "samp_c2"):
    for rj in glob.glob(f"/app/gen/{run}/out/run/*/result.json"):
        name = Path(rj).parent.name.split("--seed")[0]
        r = json.load(open(rj))
        cal[name].append(r.get("category") == "resolved")
def score(t):
    kind = srcs[t][1]
    s = {"work": -2, "final": 0, "final(hard-defect)": 0, "final(hard-qdefect)": 0,
         "hardened-unreviewed": 1, "hardened-qreviewed": 2, "hardened-reviewed": 2}.get(kind, 0)
    st = json.load(open(f"/app/gen/state/{t}.json"))
    if st.get("prompt_version") == "hard": s += 1
    hard_kind = kind.startswith("hardened")
    c = cal.get(t + "-H") if hard_kind else cal.get(t)
    if c:
        if all(c) and len(c) >= 2: s -= 10
        elif not all(c): s += 5
    return s
cands = sorted((t for t in good if t not in excl), key=lambda t: (-score(t), t))
sel = cands[:400]
(D / "selected.txt").write_text("\n".join(sorted(sel)) + "\n")
print("good", len(good), "selected", len(sel), "dropped", [(t, score(t)) for t in cands[400:]])
