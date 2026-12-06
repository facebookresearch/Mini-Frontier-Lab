import json, os, sys, time, shutil, traceback, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
import pipeline as PL
import review as R
from llm import chat
HQ = Path("/app/gen/hardened_qr"); HQ.mkdir(exist_ok=True)
HD = Path("/app/gen/hardened")
def qreview(slug):
    st_file = PL.STATE / f"{slug}.hqreview.json"
    st = {"slug": slug}
    try:
        time.sleep(5)
        src = Path("/app/gen/hq_src") / slug
        if src.exists(): shutil.rmtree(src)
        shutil.copytree(HD / slug, src)
        content, _, _, fin = chat([{"role": "user", "content": R.REVIEW_PROMPT.format(files=R.task_files_text(src))}],
                                  max_tokens=40000, temperature=0.3, thinking=True, which="qwen")
        if "VERDICT: PASS" in content and "VERDICT: FIX" not in content:
            st["verdict"] = "pass"
            if (HQ / slug).exists(): shutil.rmtree(HQ / slug)
            shutil.copytree(src, HQ / slug)
        else:
            fixes = PL.parse_files(content)
            st["verdict"] = "fix"
            if fixes:
                cur = {str(p.relative_to(src)): p.read_text() for p in src.rglob("*") if p.is_file() and p.name != "task.toml"}
                import tomllib
                idea = {"category": tomllib.loads((src / "task.toml").read_text())["metadata"]["category"]}
                cand = Path("/app/gen/review_tmp") / (slug + "-hq")
                PL.write_task(cand, fixes, idea, base=cur)
                v = PL.validate(cand, PL.VAL / slug / "hqreview")
                st["applied"] = v["ok"]
                if v["ok"]:
                    if (HQ / slug).exists(): shutil.rmtree(HQ / slug)
                    shutil.copytree(cand, HQ / slug)
    except Exception:
        st["error"] = traceback.format_exc()[-1000:]
    st_file.write_text(json.dumps(st))
    PL.log("HQREVIEW", slug, st.get("verdict"), st.get("applied"))
submitted = set()
ex = cf.ThreadPoolExecutor(40)
while True:
    for d in sorted(HD.iterdir()) if HD.exists() else []:
        slug = d.name
        if slug in submitted or not (d / "instruction.md").exists(): continue
        if (PL.STATE / f"{slug}.harden.json").exists(): continue  # DeepSeek review already done
        submitted.add(slug)
        ex.submit(qreview, slug)
    time.sleep(30)
