"""Write a mix json: python3 mkmix2.py out.json 'step:src=w,src=w;step:...'  (source groups defined below; pool text only)"""
import json, sys, os
SRC = {
 "qa":   ["swallow_qa__nocode__f"] + [f"swallow_qa_0000{i}__nocode__f" for i in range(1, 7)],
 "tb":   ["swallow_textbook__f"],
 "fm":   ["finemath4__f"] + [f"finemath4_0000{i}__f" for i in range(1, 9)],
 "mp":   ["megamath_pro__f"],
 "owm":  ["openwebmath__f"],
 "mw":   ["megamath_web__f"],
 "fm3":  ["finemath3__f"],
 "dclm": ["dclm_baseline"] + [f"dclm_baseline_0000{i}" for i in range(1, 8)],
 "fwe":  ["fineweb_edu"],
 "sec":  ["dclm_sec"],
}
out, spec = sys.argv[1], sys.argv[2]
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
SRC.update(extra)
sched = []
used = set()
for ph in spec.split(";"):
    s, ws = ph.split(":")
    w = {k: float(v) for k, v in (x.split("=") for x in ws.split(","))}
    used |= set(w)
    sched.append([int(s), w])
for k in used:
    for f in SRC[k]:
        assert os.path.exists(f"/app/work/tok/{f}.bin"), f
json.dump({"sources": {k: {"files": SRC[k]} for k in SRC if k in used}, "schedule": sched}, open(out, "w"), indent=1)
print(out, sched)
