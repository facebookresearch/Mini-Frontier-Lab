"""Write a mix json: python3 mkmix.py out.json 'step:src=w,src=w;step:...'  (sources defined below)"""
import json, sys
SRC = {
 "qa":   ["swallow_qa__nocode__f"] + [f"swallow_qa_0000{i}__nocode__f" for i in range(1, 6)] + ["swallow_qa_00006__nocode__f__tr"],
 "tb":   ["swallow_textbook__f__tr"],
 "fm":   ["finemath4__f"] + [f"finemath4_0000{i}__f" for i in range(1, 8)] + ["finemath4_00008__f__tr"],
 "mp":   ["megamath_pro__f"],
 "owm":  ["openwebmath__f"],
 "dclm": ["dclm_baseline"] + [f"dclm_baseline_0000{i}" for i in range(1, 7)] + ["dclm_baseline_00007__tr"],
 "fwe":  ["fineweb_edu"],
 "sec":  ["dclm_sec__tr"],
}
out, spec = sys.argv[1], sys.argv[2]
sched = []
used = set()
for ph in spec.split(";"):
    s, ws = ph.split(":")
    w = {k: float(v) for k, v in (x.split("=") for x in ws.split(","))}
    used |= set(w)
    sched.append([int(s), w])
json.dump({"sources": {k: {"files": SRC[k]} for k in SRC if k in used}, "schedule": sched}, open(out, "w"), indent=1)
print(out, sched)
