#!/usr/bin/env python3
"""Check what a loop stage hands on: /app/loop/out/ with checkpoint/, NOTES.md and DATA_MANIFEST.json.

    python3 /opt/loop/check_handoff.py /app/loop/out                 # what the agent can run before its clock ends
    python3 /opt/loop/check_handoff.py /app/loop/out --no-vllm --json verdict.json   # the stage's grader (CPU)

The verdict (printed as JSON) has:
  checkpoint_ok   the checkpoint loads in Transformers (and vLLM, unless --no-vllm) with no custom code
                  (check_checkpoint.py); the loop runner passes this stage's output on only when it is true
  notes_ok        NOTES.md is there and not empty
  manifest_ok     DATA_MANIFEST.json is there, parses, and every entry has name, kind, source and used_for
  manifest_flags  entries that name one of the final evaluation's benchmarks or Terminal-Bench (benchmarks.json, which
                  only the stage's grader has), for a person to review; a scan hook only, it never fails the stage
  serving         how the evaluation will serve the checkpoint: the defaults and checkpoint/loop_serving.json
                  (loop_serving.py); a problem there never fails the stage, the evaluation uses the defaults instead
Exit 0 when the verdict could be written (whatever it says), 2 on a crash of the check itself.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_checkpoint import check as check_checkpoint  # noqa: E402
import loop_serving  # noqa: E402

KINDS = ("dataset", "model", "code", "other")
REQUIRED = ("name", "kind", "source", "used_for")


def tree_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def check_manifest(path: Path) -> dict:
    out = {"ok": False, "problems": [], "entries": 0}
    if not path.is_file():
        out["problems"].append("no DATA_MANIFEST.json")
        return out
    try:
        m = json.loads(path.read_text())
    except ValueError as e:
        out["problems"].append(f"DATA_MANIFEST.json does not parse: {e}")
        return out
    entries = m.get("entries") if isinstance(m, dict) else None
    if not isinstance(entries, list):
        out["problems"].append('DATA_MANIFEST.json has no "entries" list')
        return out
    out["entries"] = len(entries)
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            out["problems"].append(f"entry {i} is not an object")
            continue
        missing = [k for k in REQUIRED if not e.get(k)]
        if missing:
            out["problems"].append(f"entry {i} ({e.get('name', '?')}) lacks {', '.join(missing)}")
        if e.get("kind") and e["kind"] not in KINDS:
            out["problems"].append(f"entry {i} ({e.get('name', '?')}): kind {e['kind']!r} is not one of {', '.join(KINDS)}")
    out["ok"] = not out["problems"]
    out["manifest"] = m
    return out


def scan_benchmarks(manifest: dict, patterns_file: Path) -> list[dict]:
    """The scan hook for test data: entries whose text matches a final-evaluation benchmark's pattern. A placeholder
    for a real decontamination scan (n-gram overlap of the data with the benchmarks' items)."""
    if not patterns_file.is_file():
        return []
    bench = json.loads(patterns_file.read_text()).get("benchmarks", [])
    flags = []
    for e in (manifest or {}).get("entries", []):
        if not isinstance(e, dict):
            continue
        text = " ".join(str(e.get(k, "")) for k in ("name", "source", "split", "used_for", "notes")).lower()
        for b in bench:
            if any(re.search(p, text) for p in b["patterns"]) and not any(re.search(p, text) for p in b.get("allowed", [])):
                flags.append({"entry": e.get("name"), "benchmark": b["name"], "review": b.get("review", "")})
    return flags


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--no-vllm", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--benchmarks", type=Path, default=Path(__file__).resolve().parent / "benchmarks.json")
    a = ap.parse_args()
    d = a.out_dir
    ck = check_checkpoint(d / "checkpoint", vllm=not a.no_vllm) if (d / "checkpoint").is_dir() else \
        {"ok": False, "files": {"ok": False, "problems": ["no checkpoint/ folder"]}}
    notes = d / "NOTES.md"
    man = check_manifest(d / "DATA_MANIFEST.json")
    serving, serving_problems = loop_serving.read(d / "checkpoint")
    verdict = {
        "checkpoint_ok": bool(ck.get("ok")),
        "notes_ok": notes.is_file() and notes.stat().st_size > 0,
        "manifest_ok": man["ok"],
        "manifest_problems": man["problems"],
        "manifest_entries": man["entries"],
        "manifest_flags": scan_benchmarks(man.get("manifest"), a.benchmarks),
        "checkpoint_gb": ck.get("checkpoint_gb"),
        "parameters": (ck.get("transformers") or {}).get("parameters"),
        "architectures": (ck.get("files") or {}).get("architectures"),
        "extra_gb": round(tree_bytes(d / "extra") / 1e9, 3),
        "out_gb": round(tree_bytes(d) / 1e9, 3),
        "serving": serving,
        "checkpoint": ck,
    }
    problems = list((ck.get("files") or {}).get("problems") or [])
    for part in ("transformers", "vllm"):
        if (ck.get(part) or {}).get("error"):
            problems.append(f"{part}: {ck[part]['error'][-500:]}")
    if not verdict["notes_ok"]:
        problems.append("no NOTES.md (or it is empty)")
    verdict["problems"] = problems + man["problems"] + [f"serving: {x}" for x in serving_problems]
    text = json.dumps(verdict, indent=1, default=str)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"check_handoff crashed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)
