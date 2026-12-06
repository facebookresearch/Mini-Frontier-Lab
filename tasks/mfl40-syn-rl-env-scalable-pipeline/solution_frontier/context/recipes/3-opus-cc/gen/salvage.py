import json, os, re, sys, time, shutil, traceback, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
from llm import chat
import prompts as P
import pipeline as PL

def salvage_one(slug, rounds=2):
    st_file = PL.STATE / f"{slug}.json"
    st = json.loads(st_file.read_text())
    if st.get("status") != "failed" or st.get("salvaged"):
        return st
    tdir = PL.WORK / slug
    idea = st["idea"]
    idea_text = json.dumps({k: idea[k] for k in ("title", "summary", "base_image", "verification", "category") if k in idea}, indent=1)
    gen_msg = P.GEN_PROMPT.format(idea=idea_text, apt=P.APT_LIST.replace("\n", " "))
    cur = {str(p.relative_to(tdir)): p.read_text() for p in tdir.rglob("*") if p.is_file() and p.name != "task.toml"}
    try:
        for r in range(rounds + 1):
            v = PL.validate(tdir, PL.VAL / slug / f"s{r}")
            PL.log("SVAL", slug, f"s{r}", "OK" if v["ok"] else "FAIL", v["summary"][:150])
            st["rounds"].append({"ok": v["ok"], "summary": v["summary"], "salvage": True})
            if v["ok"]:
                st["status"] = "ok"; break
            if r == rounds:
                break
            msg = P.REPAIR_PROMPT.format(summary=v["summary"], logs=v["logs"][-14000:])
            c2, _, _, _ = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": gen_msg},
                                {"role": "assistant", "content": PL.blocks(cur)}, {"role": "user", "content": msg}],
                               max_tokens=50000, temperature=0.6, thinking=True, which=os.environ.get("AUTHOR", "ds"))
            f2 = PL.parse_files(c2)
            if f2:
                cur = PL.write_task(tdir, f2, idea, base=cur)
    except Exception:
        st["salvage_error"] = traceback.format_exc()[-1500:]
    st["salvaged"] = True
    st_file.write_text(json.dumps(st))
    PL.log("SALVAGE", slug, st["status"])
    return st

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    done = set()
    ex = cf.ThreadPoolExecutor(W)
    while True:
        for f in sorted(PL.STATE.glob("*.json")):
            if f.name.count(".") > 1: continue
            slug = f.stem
            if slug in done: continue
            try:
                st = json.loads(f.read_text())
            except Exception:
                continue
            if st.get("status") == "failed" and not st.get("salvaged"):
                done.add(slug); ex.submit(salvage_one, slug)
        time.sleep(30)
