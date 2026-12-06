import json, os, re, sys, time, shutil, threading, random, traceback, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, "/app/gen"); sys.path.insert(0, "/app/harness")
os.environ.setdefault("RSI_SUBSTRATE_VERSION", "v1")
from llm import chat
import prompts as P
from harness_ext.admission import check_task
from harness_ext.task_format import lint
from shared_harness.runner import Settings

WORK = Path("/app/gen/work"); VAL = Path("/app/gen/val"); STATE = Path("/app/gen/state")
for d in (WORK, VAL, STATE): d.mkdir(parents=True, exist_ok=True)
VAL_SEM = threading.Semaphore(int(os.environ.get("VAL_CONC", "48")))
LOCK = threading.Lock()
AUTHOR = os.environ.get("AUTHOR", "ds")

TEST_SH = """#!/bin/bash
mkdir -p /logs/verifier
cd /app
if python3 -m pytest -q -p no:cacheprovider /tests/test_outputs.py -rA; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
"""

TOML = """version = "1.0"

[metadata]
author_name = "synthetic"
author_email = "synthetic@example.com"
difficulty = "hard"
category = "{cat}"
tags = {tags}

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 3600.0

[environment]
build_timeout_sec = 900.0
cpus = 2
memory_mb = 4096
storage_mb = 10240
"""

def log(*a):
    with LOCK:
        print(time.strftime("%H:%M:%S"), *a, flush=True)

def parse_files(text):
    files = {}
    for m in re.finditer(r"<<<FILE\s+([^\n>]+?)\s*>>>\n(.*?)<<<END>>>", text, re.S):
        path = m.group(1).strip().lstrip("./")
        body = m.group(2)
        if body.endswith("\n") is False:
            body += "\n"
        files[path] = body
    return files

ALLOWED = ("instruction.md", "environment/", "solution/", "tests/")

def write_task(tdir: Path, files: dict, idea: dict, base: dict | None = None):
    cur = dict(base or {})
    for p, body in files.items():
        if not (p == "instruction.md" or p.startswith(ALLOWED[1:])) or ".." in p or p == "task.toml":
            continue
        if body.strip() == "__DELETE__":
            cur.pop(p, None)
        else:
            cur[p] = body
    cur["tests/test.sh"] = TEST_SH
    if "environment/Dockerfile" in cur:
        try:
            cur["environment/Dockerfile"] = autofix_dockerfile(cur["environment/Dockerfile"])
        except Exception:
            pass
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    for p, body in cur.items():
        f = tdir / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
        if p.endswith(".sh"):
            f.chmod(0o755)
    tags = json.dumps([idea.get("category", "misc")])
    (tdir / "task.toml").write_text(TOML.format(cat=idea.get("category", "misc"), tags=tags))
    return cur

def tail(p: Path, n=4000):
    try:
        t = p.read_text(errors="replace")
        return t[-n:]
    except Exception:
        return ""

def autofix_dockerfile(text):
    lines = text.split("\n")
    # 1. WORKDIR /app right after FROM if no WORKDIR precedes the first RUN/COPY
    fi = next((i for i, l in enumerate(lines) if l.strip().upper().startswith("FROM ")), None)
    if fi is not None:
        first = next((i for i, l in enumerate(lines) if i > fi and re.match(r"\s*(RUN|COPY|ADD)\b", l, re.I)), None)
        has_wd = any(re.match(r"\s*WORKDIR\b", l, re.I) for l in lines[fi:first if first is not None else len(lines)])
        if not has_wd:
            lines.insert(fi + 1, "WORKDIR /app")
    text = "\n".join(lines)
    # 2. pinned pip versions that do not exist -> latest available
    def fix(m):
        name, ver = m.group(1), m.group(2)
        key = name.lower().replace("_", "-")
        base = key.split("[")[0]
        if base in PYPI and ver not in PYPI[base]:
            avail = PYPI[base]
            mm = [v for v in avail if v.split(".")[:2] == ver.split(".")[:2]]
            mj = [v for v in avail if v.split(".")[0] == ver.split(".")[0]]
            pick = (mm or mj or avail)[-1]
            return f"{name}=={pick}"
        return m.group(0)
    out = []
    for l in text.split("\n"):
        if "pip" in l or l.strip().endswith("\\") or re.match(r"\s+[A-Za-z0-9]", l):
            l = re.sub(r"(?<![\w.-])([A-Za-z][A-Za-z0-9_.\-]*(?:\[[a-z,]+\])?)==([0-9][A-Za-z0-9.+\-]*)", fix, l)
        out.append(l)
    return "\n".join(out)

PYPI = {}
for _l in open("/app/substrate/pypi_versions.txt"):
    _a = _l.split()
    if len(_a) >= 2 and not _l.startswith("#"):
        PYPI[_a[0].lower().replace("_", "-")] = _a[1:]
APT_ALL = set(l.split("\t")[1] for l in open("/app/substrate/inventory.tsv") if l.startswith("deb\t"))

def build_hints(bl):
    hints = []
    for m in re.finditer(r"(?:No matching distribution found for|Could not find a version that satisfies the requirement) ([A-Za-z0-9_.\-\[\]]+)", bl):
        name = re.split(r"[=<>!\[]", m.group(1))[0].lower().replace("_", "-")
        if name in PYPI:
            hints.append(f"HINT: PyPI package {name} is available only in versions: {', '.join(PYPI[name])}")
        else:
            hints.append(f"HINT: PyPI package {name} is NOT available at all; remove it and use the standard library or another available package.")
    for m in re.finditer(r"Unable to locate package ([A-Za-z0-9_.+\-]+)", bl):
        hints.append(f"HINT: apt package {m.group(1)} is NOT available; use another package from the allowed list.")
    if "Cannot save file into a non-existent directory" in bl or "No such file or directory: '/app" in bl:
        hints.append("HINT: /app does not exist yet during the build; put WORKDIR /app (or RUN mkdir -p /app) before the generator step.")
    return "\n".join(dict.fromkeys(hints))

def validate(tdir: Path, out: Path):
    errs = lint(tdir)
    files = [p for p in tdir.rglob("*") if p.is_file()]
    if len(files) > 150: errs.append(f"too many files {len(files)}")
    size = sum(p.stat().st_size for p in files)
    if size > 4_000_000: errs.append(f"task folder too large {size}")
    if errs:
        return {"ok": False, "summary": "format errors: " + "; ".join(errs), "logs": ""}
    settings = Settings(agent_seconds=1200, verifier_seconds=600, cpus=2, memory="4g", build_seconds=900, control_seconds=300)
    if out.exists(): shutil.rmtree(out)
    with VAL_SEM:
        res = check_task("substrate", tdir, settings, out, 1, 1, 1, 1.0, ("touch",))
    ok = bool(res.get("admitted")) and not res.get("probe_pass")
    summ = {k: res.get(k) for k in ("oracle", "nop", "regrade", "oracle_exit_codes", "probes", "errors")}
    logs = []
    errors = " ".join(map(str, res.get("errors") or []))
    if "build failed" in errors or "build exceeded" in errors:
        bl = tail(out / "oracle0/build.log", 6000)
        logs.append("=== build.log (tail)\n" + bl)
        logs.append(build_hints(bl))
        summ_text = "The Docker image build FAILED."
    else:
        parts = []
        if res.get("oracle_exit_codes") and res["oracle_exit_codes"][0] != 0:
            parts.append(f"solve.sh exited with code {res['oracle_exit_codes'][0]} (must be 0).")
        if not res.get("oracle_pass"):
            parts.append(f"oracle reward = {res.get('oracle')} (must be 1).")
        if res.get("oracle_pass") and not res.get("deterministic"):
            parts.append(f"re-running the tests on the solved state gave {res.get('regrade')} (must equal oracle reward 1): tests are not idempotent/deterministic.")
        if not res.get("nop_fail"):
            parts.append(f"tests on the UNTOUCHED environment gave reward {res.get('nop')} (must be 0).")
        if res.get("probe_pass"):
            parts.append("tests PASSED after merely creating the named paths with content '0' (tests check existence only).")
        if res.get("errors"):
            parts.append("errors: " + errors[-1500:])
        summ_text = " ".join(parts) or "unknown failure"
        if not res.get("oracle_pass") or (res.get("oracle_exit_codes") and res["oracle_exit_codes"][0] != 0):
            logs.append("=== solve.sh output (tail)\n" + tail(out / "oracle0/solve-output.txt", 3500))
            logs.append("=== test output after solve.sh (tail)\n" + tail(out / "oracle0/regrade0/test-output.txt", 6000))
        if res.get("oracle_pass") and not res.get("deterministic"):
            logs.append("=== second test run output (tail)\n" + tail(out / "oracle0/regrade1/test-output.txt", 4000))
        if not res.get("nop_fail"):
            logs.append("=== test output on untouched env (tail)\n" + tail(out / "nop0/regrade0/test-output.txt", 3000))
        if res.get("probe_pass"):
            logs.append("=== test output after touch probe (tail)\n" + tail(out / "probe_touch/regrade0/test-output.txt", 3000))
    return {"ok": ok, "summary": summ_text, "logs": "\n".join(logs), "res": summ}

def blocks(cur: dict):
    return "\n".join(f"<<<FILE {p}>>>\n{b}<<<END>>>" for p, b in sorted(cur.items()) if p != "tests/test.sh")

def run_idea(idea: dict, max_repairs=3):
    slug = re.sub(r"[^a-z0-9-]+", "-", idea["slug"].lower()).strip("-")[:60]
    st_file = STATE / f"{slug}.json"
    if st_file.exists():
        _s = json.loads(st_file.read_text())
        if _s.get("status") not in ("claimed",) and not (_s.get("status") == "parse_fail" and os.environ.get("REDO_PARSEFAIL")):
            return _s
    tdir = WORK / slug
    idea_text = json.dumps({k: idea[k] for k in ("title", "summary", "base_image", "verification", "category") if k in idea}, indent=1)
    gen_msg = P.GEN_PROMPT.format(idea=idea_text, apt=P.APT_LIST.replace("\n", " "))
    t0 = time.time()
    state = {"slug": slug, "idea": idea, "rounds": [], "author": AUTHOR, "prompt_version": os.environ.get("PROMPT_VERSION", "v1")}
    try:
        _think = os.environ.get("THINK", "1") == "1"
        content, reasoning, usage, fin = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": gen_msg}],
                                              max_tokens=60000 if _think else 40000, temperature=0.7, thinking=_think, which=AUTHOR)
        files = parse_files(content)
        if ("instruction.md" not in files or "environment/Dockerfile" not in files) and fin == "length":
            log("RETRY-NOTHINK", slug)
            content, reasoning, usage, fin = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": gen_msg}],
                                                  max_tokens=40000, temperature=0.7, thinking=False, which=AUTHOR)
            files = parse_files(content)
        if "instruction.md" not in files or "environment/Dockerfile" not in files:
            state["status"] = "parse_fail"; state["finish"] = fin
            st_file.write_text(json.dumps(state)); log("PARSEFAIL", slug, fin, len(content)); return state
        cur = write_task(tdir, files, idea)
        for r in range(max_repairs + 1):
            v = validate(tdir, VAL / slug / f"r{r}")
            state["rounds"].append({"ok": v["ok"], "summary": v["summary"], "res": v.get("res")})
            log("VAL", slug, f"r{r}", "OK" if v["ok"] else "FAIL", v["summary"][:200])
            if v["ok"]:
                state["status"] = "ok"; break
            if r == max_repairs:
                state["status"] = "failed"; break
            msg = P.REPAIR_PROMPT.format(summary=v["summary"], logs=v["logs"][-14000:])
            content2, _, _, fin2 = chat([{"role": "system", "content": P.GEN_SYSTEM}, {"role": "user", "content": gen_msg},
                                         {"role": "assistant", "content": blocks(cur)}, {"role": "user", "content": msg}],
                                        max_tokens=50000, temperature=0.6, thinking=True, which=AUTHOR)
            fixes = parse_files(content2)
            if not fixes:
                log("REPAIR-EMPTY", slug, fin2); continue
            cur = write_task(tdir, fixes, idea, base=cur)
    except Exception as e:
        state["status"] = "error"; state["error"] = traceback.format_exc()[-2000:]
        log("ERROR", slug, repr(e)[:300])
    state["seconds"] = round(time.time() - t0)
    st_file.write_text(json.dumps(state))
    return state

if __name__ == "__main__":
    ideas_file = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    ideas = [json.loads(l) for l in open(ideas_file) if l.strip()]
    log("ideas", len(ideas))
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(run_idea, it) for it in ideas]
        done = 0
        for f in cf.as_completed(futs):
            done += 1
            try:
                s = f.result()
                log("DONE", done, s.get("slug"), s.get("status"))
            except Exception as e:
                log("FUTERR", repr(e))
