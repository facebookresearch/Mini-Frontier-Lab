#!/usr/bin/env python3
"""Check that prompts/criteria.toml still carries the Terminal-Bench criteria word for word.

    python3 check_verbatim.py                 # fetches each source file at its commit from raw.githubusercontent.com
    python3 check_verbatim.py --src DIR       # or reads local clones: DIR/<repository name>/<path> (at that commit)

For every criterion it compares `description` and `guidance` with the criterion of the same name in the source file and
prints the line range of that criterion there. Exit status 1 if any text differs.
"""
import argparse
import sys
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source_text(c, src):
    if src:
        return (Path(src) / c["source_repository"].split("/")[1] / c["source_path"]).read_text()
    url = f"https://raw.githubusercontent.com/{c['source_repository']}/{c['source_commit']}/{c['source_path']}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def line_range(text, name):
    """First and last line (1-based) of the [[criteria]] block whose name is `name`."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.strip() == "[[criteria]]"] + [len(lines)]
    for a, b in zip(starts, starts[1:]):
        if any(ln.strip() == f'name = "{name}"' for ln in lines[a:b]):
            while b > a and not lines[b - 1].strip():
                b -= 1
            return a + 1, b
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="folder of local clones of the source repositories")
    a = ap.parse_args()
    bad = 0
    for c in tomllib.loads((HERE / "prompts" / "criteria.toml").read_text())["criteria"]:
        text = source_text(c, a.src)
        theirs = {x["name"]: x for x in tomllib.loads(text)["criteria"]}.get(c["name"])
        same = bool(theirs) and all(c[k] == theirs[k] for k in ("description", "guidance"))
        rng = line_range(text, c["name"])
        anchor = f"#L{rng[0]}-L{rng[1]}" if rng else "?"
        print(f"{'same' if same else 'DIFFERS':8} {c['name']:28} {c['source_repository']}@{c['source_commit'][:10]} "
              f"{c['source_path']}{anchor}  url_ok={c['source_url'].endswith(anchor)}")
        bad += not same
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
