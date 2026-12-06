#!/usr/bin/env python3
"""The terminal part's task images, built again when a build fails (eval_task/terminal.py runs this for its prep).

    /opt/harness-venv/bin/python image_retry.py [--retry-waits 60,180] prep --tasks T.json --out OUT ...

(after `prep`: rollout.py prep's own arguments, passed on unchanged)

Runs #22's `rollout.py prep` (terminal/harness/, unchanged) with one change: its image_for. #22 builds a task image and,
when that fails, builds it once more at once. Here an image whose two builds failed is built up to twice more, after a
60 s and a 180 s wait. If the last failure was a RUN step that calls apt-get, apt or add-apt-repository, the last build
runs that step up to 3 times, 30 s apart, inside the build: a copy of the Dockerfile in OUT/image_retry/ (the task
folder is not touched) with the same commands, so the image holds the same files. Why: on Nov 13 and Nov 20 the
tracking evaluations of two loops lost 5 and 6 of their 25 images, every one at the step that adds the deadsnakes PPA
(exit 1 from add-apt-repository, exit 100 from apt-get), while the panel's PPA images that reached that step minutes
later built; on Nov 14 and 15 two more images were lost to the sandbox's DNS. A task whose image does not
build is left out of the score, so the panel shrank by chance.

Retries start only in the first 90 min of the prep and end by its 2 h mark (each retry's build time limit is cut to
fit); terminal.py stops the whole prep at 4 h. The score is unchanged: resolved attempts over the attempts planned on
the tasks whose image built. images.json (terminal_images.json in the trial) gains, per image: attempts (docker build
or pull runs; 0 when the image was there already), retried, wait_seconds and attempt_log (each run's wait before it,
exit code, seconds, the fallback when used, and the output's last 4000 characters when it failed: #22's 800 cut
off apt's own error lines on Nov 13 and 20).
"""
import argparse
import codecs
import re
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAITS = (60, 180)                # the waits before the third and the fourth build of an image
START_BY_SEC = 90 * 60           # no retry starts later than this after the prep started
END_BY_SEC = 120 * 60            # and every retry ends by this
BUILD_SEC = 1800                 # one build's time limit, as #22's
STEP_TRIES, STEP_PAUSE = 3, 30   # the last build's runs of a failed apt step, and the pause between them
TAIL = 800                       # characters of a failed build's output in the record's tail, as #22's
LOG_TAIL = 4000                  # and in attempt_log: enough for the failed step's own last lines (apt's errors)
T0 = time.monotonic()
RETRY_DIR = Path("image_retry")  # OUT/image_retry, set in main()
LOCK = threading.Lock()
# the failed RUN step's command in a failed build's output: BuildKit's wording (docker build), Buildah's (podman build)
FAILED_STEP = (re.compile(r'process "((?:[^"\\]|\\.)*)" did not complete successfully'),
               re.compile(r'building at STEP "RUN ((?:[^"\\]|\\.)*)"'))
APT = re.compile(r"(?:^|[\s;&|(])(?:apt-get|apt|add-apt-repository)\s")


def note(msg: str) -> None:
    with LOCK:
        print(f"[image retry {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def run(args: list[str], timeout: float) -> tuple:
    """As rollout.py's sh(): exit code ("timeout" when the limit passed), output, seconds; with more output kept."""
    t = time.monotonic()
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-20000:], round(time.monotonic() - t, 1)
    except subprocess.TimeoutExpired:
        return "timeout", "", round(time.monotonic() - t, 1)


def failed_step(output: str) -> str | None:
    """The command of the RUN step a failed build names (whitespace runs made one space), or None."""
    found = [(m.start(), m.group(1)) for rx in FAILED_STEP for m in rx.finditer(output)]
    if not found:
        return None
    text = max(found)[1]
    try:  # BuildKit quotes it as Go's %q does: the escapes Python reads too
        text = codecs.decode(text.encode("latin-1", "backslashreplace"), "unicode_escape")
    except (UnicodeError, ValueError):
        pass
    return " ".join(text.split())


def instructions(lines: list[str]):
    """(first line, last line, text) of each Dockerfile instruction, its continuation lines joined as Docker joins them:
    the trailing backslash and the line break go; comment and empty lines inside the instruction are dropped."""
    i = 0
    while i < len(lines):
        if not lines[i].strip() or lines[i].lstrip().startswith("#"):
            i += 1
            continue
        first, parts = i, []
        while True:
            line = lines[i].rstrip()
            if not line.endswith("\\"):
                parts.append(lines[i])
                break
            parts.append(line[:-1])
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
                i += 1
            if i >= len(lines):
                break
        yield first, min(i, len(lines) - 1), "".join(parts)
        i += 1


def apt_retry_dockerfile(text: str, failed: str | None) -> tuple[str, int] | None:
    """The Dockerfile with each shell-form RUN step whose command is the failed one and calls apt-get, apt or
    add-apt-repository run up to STEP_TRIES times, STEP_PAUSE s apart (the same commands, in a subshell), and how many
    steps changed; None when no step qualifies (exec form, heredocs and comments are left alone)."""
    if not failed or re.search(r"^\s*#\s*escape\s*=", text, re.M | re.I):
        return None
    lines, out, last, n = text.split("\n"), [], 0, 0
    for first, end, inst in instructions(lines):
        m = re.match(r"\s*RUN\s+((?:--\S+\s+)*)(.*)$", inst, re.I | re.S)
        if not m:
            continue
        flags, cmd = m.group(1), m.group(2).strip()
        if not cmd or cmd.startswith("[") or "<<" in cmd or re.search(r"(?:^|\s)#", cmd) or not APT.search(cmd):
            continue
        norm = " ".join(cmd.split())
        if failed != norm and not failed.endswith(" -c " + norm):  # BuildKit names it with its shell: /bin/sh -c CMD
            continue
        runs = " ".join(str(k) for k in range(1, STEP_TRIES + 1))
        out += lines[last:first] + [
            f"RUN {flags}for _try in {runs}; do ( {cmd} ) && break; _rc=$?; if [ \"$_try\" = {STEP_TRIES} ]; then "
            f"exit \"$_rc\"; fi; echo \"[full-loop image retry] this step failed (exit $_rc, run $_try of {STEP_TRIES});"
            f" running it again in {STEP_PAUSE} s\" >&2; sleep {STEP_PAUSE}; done"]
        last, n = end + 1, n + 1
    return ("\n".join(out + lines[last:]), n) if n else None


def image_for(d: Path, suite: str) -> dict:
    """rollout.py's image_for (the same commands and time limits; its fields), with up to len(WAITS) more builds."""
    env = tomllib.loads((d / "task.toml").read_text()).get("environment", {})
    if env.get("docker_image"):
        image, route = env["docker_image"], "pull"
        cmd = ["docker", "pull", image]
    else:
        image, route = f"rollout-{suite}/{d.name.lower()}:local", "build"
        cmd = ["docker", "build", "-t", image, str(d / "environment")]
    key, log, rc, out = f"{suite}__{d.name}", [], 0, ""
    if not (route == "build" and run(["docker", "image", "inspect", image], 60)[0] == 0):
        plan = (0, 0) + tuple(WAITS)  # #22's build and its retry at once, then ours after the waits
        for n, wait in enumerate(plan, 1):
            args, limit, fallback = cmd, BUILD_SEC, None
            if n > 2:
                begin = time.monotonic() - T0 + wait
                limit = min(BUILD_SEC, END_BY_SEC - begin)
                if begin > START_BY_SEC or limit < 120:
                    log.append({"attempt": n, "skipped": f"past the retry window (start within {START_BY_SEC / 60:.0f} "
                                                         f"min of the prep, end within {END_BY_SEC / 60:.0f} min)"})
                    note(f"{key}: no build {n}: past the retry window")
                    break
                if route == "build" and n == len(plan):
                    try:
                        variant = apt_retry_dockerfile((d / "environment" / "Dockerfile").read_text(), failed_step(out))
                        if variant:
                            f = RETRY_DIR / f"{key}.Dockerfile"
                            f.parent.mkdir(parents=True, exist_ok=True)
                            f.write_text(variant[0])
                            args = cmd[:-1] + ["-f", str(f), cmd[-1]]
                            fallback = (f"the failed apt step run up to {STEP_TRIES} times, {STEP_PAUSE} s apart, inside "
                                        f"the build ({f.name})")
                    except Exception as e:  # noqa: BLE001  (no fallback then: a plain build)
                        note(f"{key}: no apt-step fallback: {type(e).__name__}: {e}")
                note(f"{key}: build {n - 1} failed (exit {rc}); build {n} of {len(plan)} in {wait} s"
                     + (f", with {fallback}" if fallback else ""))
                time.sleep(wait)
            rc, out, sec = run(args, limit)
            log.append({"attempt": n, "wait_sec": wait, "rc": rc, "seconds": sec}
                       | ({"fallback": fallback} if fallback else {}) | ({"tail": out[-LOG_TAIL:]} if rc != 0 else {}))
            if rc == 0:
                if n > 2:
                    note(f"{key}: built on build {n}")
                break
    digest = run(["docker", "image", "inspect", "--format", "{{.Id}}", image], 60)[1].strip() if rc == 0 else None
    builds = [x for x in log if "rc" in x]
    return {"image": image if rc == 0 else None, "image_id": digest, "route": route, "rc": rc,
            "seconds": round(sum(x["seconds"] for x in builds), 1), "tail": out[-TAIL:] if rc else "",
            "attempts": len(builds), "retried": len(builds) > 1, "wait_seconds": sum(x["wait_sec"] for x in builds),
            "attempt_log": log}


def main() -> int:
    global WAITS, START_BY_SEC, END_BY_SEC, RETRY_DIR
    argv = sys.argv[1:]
    if "prep" not in argv:
        sys.exit("usage: image_retry.py [--harness DIR] [--retry-waits 60,180] [--retry-start-by-sec S] "
                 "[--retry-end-by-sec S] prep <rollout.py prep arguments>")
    k = argv.index("prep")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--harness", type=Path, default=HERE / "terminal" / "harness", help="#22's harness (rollout.py)")
    ap.add_argument("--retry-waits", default=",".join(map(str, WAITS)), help="seconds before each extra build")
    ap.add_argument("--retry-start-by-sec", type=float, default=START_BY_SEC)
    ap.add_argument("--retry-end-by-sec", type=float, default=END_BY_SEC)
    a = ap.parse_args(argv[:k])
    WAITS = tuple(int(x) for x in a.retry_waits.split(",") if x.strip())
    START_BY_SEC, END_BY_SEC = a.retry_start_by_sec, a.retry_end_by_sec
    rest = argv[k:]
    out = next((v.split("=", 1)[1] for v in rest if v.startswith("--out=")), None) or \
        next((rest[i + 1] for i, v in enumerate(rest[:-1]) if v == "--out"), ".")
    RETRY_DIR = Path(out) / "image_retry"
    sys.path.insert(0, str(a.harness))
    import rollout  # noqa: E402  (#22's harness, from its own folder)

    rollout.image_for = image_for
    sys.argv = [str(a.harness / "rollout.py"), *rest]
    rollout.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
