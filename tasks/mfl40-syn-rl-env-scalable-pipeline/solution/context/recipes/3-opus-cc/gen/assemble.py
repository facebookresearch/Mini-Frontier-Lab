import json, glob, os, shutil, sys, collections
from pathlib import Path
G = Path("/app/gen")
def jload(p):
    try: return json.load(open(p))
    except Exception: return None
def choose(slug):
    hd = G / "hardened" / slug; hq = G / "hardened_qr" / slug; fin = G / "final" / slug; wk = G / "work" / slug
    hs = jload(G / "state" / f"{slug}.harden.json") or {}
    hqs = jload(G / "state" / f"{slug}.hqreview.json") or {}
    fin_ok = (fin / "instruction.md").exists()
    if (hd / "instruction.md").exists():
        if hs.get("status") == "ok" and hs.get("review") in ("pass", "fixed"):
            return hd, "hardened-reviewed"
        if (hq / "instruction.md").exists():
            return hq, "hardened-qreviewed"
        if hs.get("status") == "ok" and hs.get("review") in ("fix-noapply", "fix-failed") and fin_ok:
            return fin, "final(hard-defect)"
        if hqs.get("verdict") == "fix" and not hqs.get("applied") and fin_ok:
            return fin, "final(hard-qdefect)"
        return hd, "hardened-unreviewed"
    if fin_ok:
        return fin, "final"
    return wk, "work"
def candidates():
    res = {}
    for f in sorted(glob.glob(str(G / 'state/*.json'))):
        if Path(f).name.count('.') > 1: continue
        s = jload(f) or {}
        if s.get('status') != 'ok': continue
        res[s['slug']] = choose(s['slug'])
    return res
if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    exclude = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
    c = candidates()
    OUT.mkdir(parents=True, exist_ok=True)
    for d in OUT.iterdir():
        shutil.rmtree(d)
    srcs = {}
    for slug, (src, kind) in sorted(c.items()):
        if slug in exclude: continue
        shutil.copytree(src, OUT / slug, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        srcs[slug] = [str(src), kind]
    json.dump(srcs, open(str(OUT) + ".sources.json", "w"), indent=1)
    print("assembled", len(srcs), dict(collections.Counter(k for _, k in srcs.values())))
