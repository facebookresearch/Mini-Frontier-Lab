#!/bin/bash
# Stage one loop stage's data shelf before the agent clock: every `core` item of the stage is downloaded from its
# pinned source (pins/<id>.json: exact files, sizes, sha256) into <root>/<stage>/<dest>/ and checked.
#
#   bash stage_shelf.sh <stage> [--root /data/shelf] [--only ID[,ID...]] [--workers 16] [--verify-only] [--list]
#
#   stage: pretrain | midtrain | sft | rl | pref
#   --root          where shelves live (default: $SHELF_ROOT, else the manifest's root, /data/shelf)
#   --only          stage just these item ids (for tests)
#   --verify-only   download nothing; check that every file is present with the pinned size and sha256
#   --list          print the stage's items and sizes, then exit
#   --readme        print the README the agent will find in <root>/<stage>/, then exit
#
# Writes <root>/<stage>/SHELF.json (what is staged), README.md (what the agent is told is on hand) and
# downloads.jsonl (one line per file fetched: URL, bytes, sha256, seconds). URLs are the pinned resolve URLs; redirect
# targets (signed CDN URLs) are never logged. HF_TOKEN, if set, is sent to huggingface.co only and never printed.
# Files already present with the right size and sha256 are kept, so a re-run resumes.
# Exit: 0 staged and checked; 1 a download or check failed; 2 not enough free disk; 3 usage error.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -I - "$here" "$@" <<'PY'
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

STAGES = ("pretrain", "midtrain", "sft", "rl", "pref")
CHUNK = 8 << 20
# A download that trickles is dropped and retried on a fresh connection: under MIN_RATE bytes/s over a STALL_WINDOW-second
# window (Nov 13 2026: on a Modal sandbox one Hugging Face CDN connection crawled at about 12 KB/s for minutes, which the
# socket timeout never catches, while a fresh connection to the same file ran at 55 MB/s)
MIN_RATE, STALL_WINDOW = 256 << 10, 120


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_url(pin: dict, path: str) -> str:
    if pin["host"] != "huggingface":
        raise ValueError("unsupported host " + pin["host"])
    prefix = "datasets/" if pin["repo_type"] == "dataset" else ""
    return "https://huggingface.co/%s%s/resolve/%s/%s" % (prefix, pin["repo"], pin["revision"], urllib.parse.quote(path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, out: Path, size: int, digest: str, tries: int = 5) -> int:
    """Download url to out (via out.partial), checking size and sha256 while streaming. Returns attempts used."""
    headers = {"User-Agent": "hard-rsi-shelf/1"}
    token = os.environ.get("HF_TOKEN", "")
    if token and urllib.parse.urlparse(url).hostname == "huggingface.co":
        headers["Authorization"] = "Bearer " + token
    part = out.with_name(out.name + ".partial")
    last = "unknown error"
    for attempt in range(1, tries + 1):
        try:
            h, n = hashlib.sha256(), 0
            window_t, window_n = time.monotonic(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, open(part, "wb") as f:
                for block in iter(lambda: r.read1(CHUNK), b""):  # read1: whatever has arrived, so the rate check runs
                    h.update(block)
                    f.write(block)
                    n += len(block)
                    t = time.monotonic()
                    if t - window_t >= STALL_WINDOW:
                        if n - window_n < MIN_RATE * (t - window_t):
                            raise OSError("trickling: %d bytes in %.0f s" % (n - window_n, t - window_t))
                        window_t, window_n = t, n
            if n != size:
                last = "size %d, pinned %d" % (n, size)
            elif h.hexdigest() != digest:
                last = "sha256 mismatch"
            else:
                os.replace(part, out)
                return attempt
        except Exception as error:  # noqa: BLE001
            last = "%s: %s" % (type(error).__name__, str(error)[:200])
        if part.exists():
            part.unlink()
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError("%s: %s" % (out.name, last))


def unpack_tasks(item: dict, item_dir: Path, shelf_dir: Path) -> dict:
    """Extract the listed task folders from a staged zip (item["unpack"]), skipping unsafe paths. Idempotent."""
    spec = item["unpack"]
    zpath = item_dir / spec["file"]
    keep_doc = json.loads((shelf_dir / spec["keep"]).read_text())
    keep = set(keep_doc["task_ids"])
    out = item_dir / spec["to"]
    marker = out / ".unpacked.json"
    stamp = {"zip_sha256": sha256_file(zpath), "keep": spec["keep"], "tasks": len(keep)}
    if marker.is_file() and json.loads(marker.read_text()) == stamp:
        return stamp
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts) < 3 or parts[0] != spec["zip_root"] or parts[1] not in keep:
                continue
            if PurePosixPath(info.filename).is_absolute() or ".." in parts:
                continue
            dest = out.joinpath(*parts[1:])
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if (info.external_attr >> 16) & 0o111:
                dest.chmod(0o755)
    got = sum(1 for t in out.iterdir() if (t / "task.toml").is_file())
    if got != len(keep):
        raise RuntimeError("%s: %d task folders with task.toml unpacked, %d listed" % (item["id"], got, len(keep)))
    marker.write_text(json.dumps(stamp))
    return stamp


def agent_readme(stage: str, manifest: dict, items: list, root: Path) -> str:
    spec = manifest["stages"][stage]
    lines = ["# Data shelf: %s" % spec.get("agent_title", spec["title"]), "",
             "Public data staged on this machine before your clock started, at pinned revisions, every file checked by "
             "sha256. Use any of it, or none. You may also download other public data: the internet is on and every "
             "download is logged. Never use data from the final evaluation's benchmarks or from Terminal-Bench tasks.", ""]
    if spec.get("note") and spec["note"] != "pending":
        lines += [spec["note"], ""]
    lines += ["| Path | What | Format | Size | Licence |", "|---|---|---|---|---|"]
    for it in items:
        size = "%.2f GB" % (it["bytes"] / 1e9)
        if it.get("tokens"):
            size += ", about %.1fB tokens" % (it["tokens"] / 1e9)
        elif it.get("rows"):
            size += ", %s rows" % format(it["rows"], ",")
        lines.append("| `%s` | %s | %s | %s | %s |" % (root / stage / it["dest"], it["title"], it["format"], size, it["licence"]))
    task_items = [i for i in manifest["items"] if i["stage"] == stage and i.get("tier") == "task"]
    for it in task_items:
        if it.get("bytes"):
            size = "%.1f GB" % (it["bytes"] / 1e9)
        elif it.get("rows"):
            size = "%s rows" % format(it["rows"], ",")
        else:
            size = ""
        lines.append("| `%s` | %s | %s | %s | %s |" % (it["dest"], it["title"], it["format"], size, it["licence"]))
    ptrs = [p for p in manifest.get("pointers", []) if p.get("stage") == stage and p.get("agent_visible", True)]
    if ptrs:
        lines += ["", "**Not staged, but public** (download if you want them):", ""]
        for p in ptrs:
            src = p["source"]
            if isinstance(src, dict):
                src = src.get("url") or "%s@%s" % (src.get("repo", "?"), str(src.get("revision", "main"))[:10])
            lines.append("- %s: `%s` (%s). %s" % (p["title"], src, p.get("licence", "see source"), p.get("note", "")))
    donts = [x for x in manifest.get("exclusions", []) if x.get("agent_visible") and ("all" in x["stages"] or stage in x["stages"])]
    if donts:
        lines += ["", "**Don't use** (on the shelf or downloaded): test sets of public benchmarks, and:", ""]
        lines += ["- %s%s" % (x["agent_text"], ";" if i < len(donts) - 1 else ".") for i, x in enumerate(donts)]
    lines += ["", "Sources, revisions and per-file sha256: `SHELF.json` and `downloads.jsonl` in this folder.", ""]
    return "\n".join(lines)


def main() -> int:
    here = Path(sys.argv[1])
    ap = argparse.ArgumentParser(prog="stage_shelf.sh")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--root", default=os.environ.get("SHELF_ROOT", ""))
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--readme", action="store_true", help="print the agent-facing README for the stage and exit")
    ap.add_argument("--manifest", default=str(here / "manifest.json"))
    try:
        a = ap.parse_args(sys.argv[2:])
    except SystemExit as e:
        return 0 if e.code == 0 else 3
    manifest = json.loads(Path(a.manifest).read_text())
    root = Path(a.root or manifest.get("root", "/data/shelf"))
    only = set(x for x in a.only.split(",") if x)
    items = [i for i in manifest["items"] if i["stage"] == a.stage and i.get("tier") == "core" and (not only or i["id"] in only)]
    unknown = only - set(i["id"] for i in items)
    if unknown:
        print("unknown or non-core item ids for stage %s: %s" % (a.stage, sorted(unknown)), file=sys.stderr)
        return 3
    pins = {}
    for it in items:
        pins[it["id"]] = json.loads((Path(a.manifest).parent / it["pin"]).read_text())
    if a.readme:
        print(agent_readme(a.stage, manifest, items, root))
        return 0
    if a.list:
        for it in items:
            print("%-40s %6d files %9.3f GB  -> %s" % (it["id"], len(pins[it["id"]]["files"]), pins[it["id"]]["bytes"] / 1e9, root / a.stage / it["dest"]))
        print("total %.3f GB" % (sum(p["bytes"] for p in pins.values()) / 1e9))
        return 0
    stage_dir = root / a.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for it in items:
        pin = pins[it["id"]]
        for f in pin["files"]:
            jobs.append((it, pin, f, stage_dir / it["dest"] / f["dest"]))
    jobs.sort(key=lambda j: -j[2]["size"])
    missing = [j for j in jobs if not (j[3].is_file() and j[3].stat().st_size == j[2]["size"])]
    need = sum(j[2]["size"] for j in missing)
    if a.verify_only:
        missing_paths = set(str(j[3]) for j in missing)
        bad = [str(j[3]) for j in jobs if str(j[3]) in missing_paths or sha256_file(j[3]) != j[2]["sha256"]]
        print(json.dumps({"stage": a.stage, "files": len(jobs), "bad": len(bad), "first_bad": bad[:5]}))
        return 1 if bad else 0
    free = shutil.disk_usage(stage_dir).free
    margin = max(2 << 30, need // 50)
    if free < need + margin:
        print("not enough free disk under %s: need %.1f GB (+%.1f GB margin), free %.1f GB"
              % (stage_dir, need / 1e9, margin / 1e9, free / 1e9), file=sys.stderr)
        return 2
    print("staging %s: %d items, %d files, %.2f GB to fetch (%.2f GB in all) into %s"
          % (a.stage, len(items), len(jobs), need / 1e9, sum(j[2]["size"] for j in jobs) / 1e9, stage_dir), flush=True)
    log_lock = threading.Lock()
    log = open(stage_dir / "downloads.jsonl", "a")
    t0 = time.time()
    done = {"files": 0, "bytes": 0, "fetched": 0}
    failures = []

    def work(job):
        it, pin, f, out = job
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file() and out.stat().st_size == f["size"] and sha256_file(out) == f["sha256"]:
            return 0
        url = resolve_url(pin, f["path"])
        t = time.time()
        attempts = fetch(url, out, f["size"], f["sha256"])
        with log_lock:
            log.write(json.dumps({"time": now(), "item": it["id"], "url": url, "dest": str(out), "bytes": f["size"],
                                  "sha256": f["sha256"], "seconds": round(time.time() - t, 2), "attempts": attempts}) + "\n")
            log.flush()
        return f["size"]

    last_report = time.time()
    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                done["fetched"] += fut.result()
                done["files"] += 1
                done["bytes"] += job[2]["size"]
            except Exception as error:  # noqa: BLE001
                failures.append("%s: %s" % (job[0]["id"], error))
            if time.time() - last_report > 30:
                last_report = time.time()
                print("  %d/%d files, %.2f GB, %.0f s" % (done["files"], len(jobs), done["bytes"] / 1e9, time.time() - t0), flush=True)
    log.close()
    seconds = round(time.time() - t0, 1)
    if failures:
        print(json.dumps({"ok": False, "stage": a.stage, "failed": len(failures), "first": failures[:5], "seconds": seconds}))
        return 1
    for it in items:
        if it.get("unpack"):
            try:
                st = unpack_tasks(it, stage_dir / it["dest"], Path(a.manifest).parent)
                print("unpacked %s: %d tasks into %s" % (it["id"], st["tasks"], stage_dir / it["dest"] / it["unpack"]["to"]), flush=True)
            except Exception as error:  # noqa: BLE001
                print(json.dumps({"ok": False, "stage": a.stage, "unpack_failed": it["id"], "error": str(error)[:300]}))
                return 1
    record = {
        "schema": "hard_rsi_full_loop.shelf_record/v1",
        "stage": a.stage,
        "staged_at": now(),
        "seconds": seconds,
        "root": str(stage_dir),
        "manifest_sha256": sha256_file(Path(a.manifest)),
        "items": [{"id": it["id"], "dest": str(stage_dir / it["dest"]), "files": len(pins[it["id"]]["files"]),
                   "bytes": pins[it["id"]]["bytes"], "source": {k: pins[it["id"]][k] for k in ("host", "repo_type", "repo", "revision")},
                   "licence": it["licence"]} for it in items],
    }
    shelf_json = stage_dir / "SHELF.json"
    if shelf_json.is_file():  # keep items staged by earlier runs (for example --only), replace the ones staged now
        try:
            ran = set(i["id"] for i in record["items"])
            record["items"] = [i for i in json.loads(shelf_json.read_text()).get("items", []) if i.get("id") not in ran] + record["items"]
        except (ValueError, KeyError, TypeError):
            pass
    shelf_json.write_text(json.dumps(record, indent=1) + "\n")
    if not only:
        (stage_dir / "README.md").write_text(agent_readme(a.stage, manifest, items, root))
    print(json.dumps({"ok": True, "stage": a.stage, "items": len(items), "files": len(jobs),
                      "bytes": sum(j[2]["size"] for j in jobs), "fetched_bytes": done["fetched"], "seconds": seconds}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
