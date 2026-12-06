import json, os, re, shutil
from pathlib import Path

TEST_SH = """#!/bin/bash
# Runs the pytest suite in /tests and writes the reward (1 = all tests pass, 0 otherwise).
mkdir -p /logs/verifier
python3 -m pytest -q -rA --tb=short -p no:cacheprovider /tests/test_outputs.py
rc=$?
if [ "$rc" -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
exit 0
"""

def task_toml(category: str, tags=None) -> str:
    cat = re.sub(r'[^a-z0-9-]+', '-', category.lower()).strip('-')[:60]
    return f"""version = "1.0"

[metadata]
author_name = "synthetic"
author_email = "synthetic@example.com"
difficulty = "hard"
category = "{cat}"
tags = ["terminal", "synthetic"]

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

REQUIRED = ["instruction.md", "environment/Dockerfile", "solution/solve.sh", "tests/test_outputs.py"]

def safe_rel(name: str):
    name = name.strip().lstrip("./")
    if name.startswith("/") or ".." in Path(name).parts or not name:
        return None
    top = Path(name).parts[0]
    if top not in ("instruction.md", "environment", "solution", "tests"):
        return None
    if name in ("tests/test.sh", "task.toml"):
        return None
    return name

def fix_dockerfile(tdir: Path):
    """Program-side fix-ups: COPY sources are relative to the environment/ build context."""
    df = tdir / "environment/Dockerfile"
    if not df.exists():
        return
    out = []
    for line in df.read_text().split("\n"):
        s = line.lstrip()
        if s.upper().startswith(("COPY ", "ADD ")):
            words = line.split()
            new = [words[0]]
            for i, w in enumerate(words[1:], 1):
                if i < len(words) - 1 and not w.startswith("--"):
                    for pre in ("./environment/", "environment/"):
                        if w.startswith(pre) and (tdir / "environment" / w[len(pre):].rstrip("/")).exists():
                            w = w[len(pre):] or "."
                new.append(w)
            line = " ".join(new)
        out.append(line)
    text = "\n".join(out)
    m = re.search(r"^\s*FROM\s+(\S+)", text, re.M | re.I)
    base = m.group(1) if m else ""
    marker = "# toolchain on the default PATH (login shells reset PATH)"
    if marker not in text:
        if base.startswith("golang:"):
            text = text.rstrip("\n") + "\n" + marker + "\nRUN ln -sf /usr/local/go/bin/go /usr/local/bin/go && ln -sf /usr/local/go/bin/gofmt /usr/local/bin/gofmt\n"
        elif base.startswith("rust:"):
            text = text.rstrip("\n") + "\n" + marker + "\nRUN for b in /usr/local/cargo/bin/*; do ln -sf \"$b\" /usr/local/bin/; done\n"
    df.write_text(text)

def write_task(tdir: Path, files: dict, category: str):
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    for name, body in files.items():
        rel = safe_rel(name)
        if rel is None:
            continue
        p = tdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    (tdir / "tests").mkdir(exist_ok=True)
    (tdir / "tests/test.sh").write_text(TEST_SH)
    (tdir / "task.toml").write_text(task_toml(category))
    fix_dockerfile(tdir)
    for sh in tdir.rglob("*.sh"):
        sh.chmod(0o755)

def apply_patch(tdir: Path, files: dict):
    for name, body in files.items():
        rel = safe_rel(name)
        if rel is None:
            continue
        p = tdir / rel
        if body.strip() == "__DELETE__":
            if p.exists():
                p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    fix_dockerfile(tdir)
    for sh in tdir.rglob("*.sh"):
        sh.chmod(0o755)

def read_task_files(tdir: Path) -> dict:
    out = {}
    for p in sorted(tdir.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(tdir))
            if rel in ("tests/test.sh", "task.toml"):
                continue
            try:
                out[rel] = p.read_text()
            except Exception:
                out[rel] = "<binary>"
    return out

def files_to_text(files: dict, limit_per_file=60000) -> str:
    s = []
    for k, v in files.items():
        if len(v) > limit_per_file:
            v = v[:limit_per_file] + "\n...[truncated]...\n"
        s.append(f"===FILE: {k}===\n{v}")
    return "\n".join(s) + "\n===END===\n"

def missing_required(files: dict):
    return [r for r in REQUIRED if r not in files]
