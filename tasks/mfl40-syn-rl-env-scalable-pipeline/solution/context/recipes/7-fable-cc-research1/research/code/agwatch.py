"""Record agent attempt results as soon as they finish (independent of the lanes)."""
import json, re, time, hashlib
from pathlib import Path
ROOT=Path('/tmp/forge'); AG=ROOT/'ag'; AG0=ROOT/'ag0'; PROG=ROOT/'progress'
FAIL_EXITS=("Submitted","LimitsExceeded","RepeatedFormatError@token_cap")
V0=set("VWX")
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
seen=set()
while True:
    for p in ROOT.glob("stage/ag*/sample_*/run/*/result.json"):
        if p in seen: continue
        st=p.parents[3]; lane=st.name[2:-3]
        m=re.fullmatch(r"(.+)--seed-(\d+)",p.parent.name)
        if not m: continue
        slug,seed=m.group(1),int(m.group(2))
        try: r=json.loads(p.read_text())
        except Exception: continue
        if "category" not in r: continue
        cur=dg(st/"tasks"/slug)
        x=r.get("agent_exit")
        if x=="RepeatedFormatError" and r.get("format_error_at_token_cap"): x="RepeatedFormatError@token_cap"
        cat=r.get("category","missing")
        rec=dict(slug=slug,seed=seed,dg=cur,category=cat,agent_exit=x,resolved=(cat=="resolved"),finished_failure=(cat=="unresolved" and x in FAIL_EXITS),secs=(r.get("timings") or {}).get("agent_seconds"),stage=str(st))
        if cat in ("infrastructure_failure","missing"):
            seen.add(p); print(time.strftime("%H:%M:%S"),lane,slug,seed,cat,"(not recorded)",flush=True)
            try:
                import os
                os.rmdir(ROOT/"aglock"/(f"v0.{slug}" if lane[:1] in V0 else f"{slug}.{seed}.{cur}"))
            except Exception: pass
            continue
        if lane[:1] in V0:
            (AG0/f"{slug}.json").write_text(json.dumps(rec))
            if rec["resolved"]: (PROG/f"{slug}.qpass").write_text("agent-v0")
            elif rec["finished_failure"]:
                qf=ROOT/"xs"/"q"/f"{slug}.0.json"
                if not qf.exists(): qf.write_text(json.dumps(dict(slug=slug,ok=False,reason="v0-agent-fail",fake=True)))
        else:
            (AG/f"{slug}.{seed}.json").write_text(json.dumps(rec))
        seen.add(p)
        print(time.strftime("%H:%M:%S"),lane,slug,seed,cat,x,rec["secs"],flush=True)
    time.sleep(15)
