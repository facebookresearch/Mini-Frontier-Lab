"""Whole-task view for the specification judge.

The judge model reads one text rendering of a delivered Harbor task folder: the instruction in full, every file
under tests/ (source files in full, data files decompressed and - only when they are too large - shortened by
structure), the reference solution, the environment's files (archives opened, SQLite files dumped) and task.toml.
Nothing here executes task code: generated test inputs are shown as the generator's source plus whatever fixture
data the task ships.
"""
import gzip
import io
import json
import sqlite3
import tarfile
import tempfile
import zipfile
from pathlib import Path

# Characters. A 65,536-token judge context holds about 115,000 characters of these files (2.4-3.4 characters per
# token: JSON digits are the densest) and still leaves the reply 20,000+ tokens; run.py lowers the budget and
# renders again when the server reports that prompt + reply do not fit.
DEFAULT_BUDGET = 112_000
SECTION_ORDER = ("instruction", "tests", "solution", "environment", "meta")
SOURCE_SUFFIXES = {".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".ts", ".java", ".rb", ".go", ".rs", ".c", ".h",
                   ".cc", ".cpp", ".hpp", ".pl", ".lua", ".awk", ".sed", ".sql", ".hs", ".ml", ".php", ".r", ".jl"}


def _section(rel):
    top = rel.split("/", 1)[0]
    if rel == "instruction.md":
        return "instruction"
    if top in ("tests", "solution", "environment"):
        return top
    return "meta"


def _is_binary(raw):
    if b"\0" in raw[:8192]:
        return True
    try:
        raw[:8192].decode("utf-8")
    except UnicodeDecodeError as e:
        return e.start < 8000   # a cut multi-byte character at the very end is not binary
    return False


def _shrink_json(obj, max_items, max_str, max_keys):
    """A copy of obj with long lists, objects and strings cut, each cut marked in place."""
    if isinstance(obj, dict):
        keys = list(obj)
        out = {k: _shrink_json(obj[k], max_items, max_str, max_keys) for k in keys[:max_keys]}
        if len(keys) > max_keys:
            out["..."] = f"{len(keys) - max_keys} more keys omitted"
        return out
    if isinstance(obj, list):
        out = [_shrink_json(v, max_items, max_str, max_keys) for v in obj[:max_items]]
        if len(obj) > max_items:
            out.append(f"... {len(obj) - max_items} more items omitted")
        return out
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + f"... [{len(obj) - max_str} more characters omitted]"
    return obj


LEVELS = ((400, 8000, 400), (60, 3000, 120), (24, 1500, 60), (12, 800, 40), (8, 400, 24), (5, 240, 16),
          (3, 160, 10), (2, 100, 6))


def _fit_text(text, cap):
    """text if it fits, else (for JSON / JSON-lines) a structurally shortened copy, else head + tail."""
    if len(text) <= cap:
        return text, None
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines and all(ln.lstrip()[:1] in "{[" for ln in lines[:20]):
            try:
                obj = [json.loads(ln) for ln in lines]
            except ValueError:
                obj = None
    if obj is not None:
        for level in LEVELS:
            cut = json.dumps(_shrink_json(obj, *level), ensure_ascii=False, separators=(", ", ": "))
            if len(cut) <= cap:
                return cut, f"JSON shortened by structure from {len(text)} characters; omissions are marked in place"
    head, tail = cap * 3 // 4, cap // 4
    return (text[:head] + f"\n[... {len(text) - head - tail} characters omitted ...]\n" + text[-tail:],
            f"shortened from {len(text)} characters (head and tail kept)")


def _sqlite_dump(raw, cap):
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        tmp.write(raw)
        tmp.flush()
        db = sqlite3.connect(f"file:{tmp.name}?mode=ro", uri=True)
        try:
            out = []
            rows = db.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY rowid")
            for kind, name, sql in rows.fetchall():
                out.append(f"-- {kind} {name}\n{sql};")
                if kind == "table":
                    quoted = '"' + name.replace('"', '""') + '"'
                    n = db.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
                    for row in db.execute(f"SELECT * FROM {quoted} LIMIT 40"):
                        out.append(repr(row))
                    if n > 40:
                        out.append(f"-- ... {n - 40} more rows")
            return "\n".join(out)[:cap]
        finally:
            db.close()


MAX_ARCHIVE_MEMBERS = 40   # a bigger archive (a source tree to build, a corpus) is listed, not shown


def _members(rel, raw):
    """(path, bytes, note) for a file, opening .gz / .tar(.gz) / .zip containers one level deep."""
    low = rel.lower()
    try:
        if low.endswith((".tar.gz", ".tgz", ".tar", ".zip")):
            if low.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    infos = [i for i in zf.infolist() if not i.is_dir()]
                    names = [i.filename for i in infos]
                    if len(infos) <= MAX_ARCHIVE_MEMBERS:
                        return [(f"{rel}!{i.filename}", zf.read(i) if i.file_size <= 4_000_000 else b"\0",
                                 "archive member") for i in infos] or [(rel, b"", "empty archive")]
            else:
                with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                    infos = [m for m in tf.getmembers() if m.isfile()]
                    names = [m.name for m in infos]
                    if len(infos) <= MAX_ARCHIVE_MEMBERS:
                        return [(f"{rel}!{m.name}", tf.extractfile(m).read() if m.size <= 4_000_000 else b"\0",
                                 "archive member") for m in infos] or [(rel, b"", "empty archive")]
            listing = "\n".join(names[:150]) + (f"\n... {len(names) - 150} more" if len(names) > 150 else "")
            return [(rel, listing.encode(), f"archive of {len(names)} files: names only")]
        if low.endswith(".gz"):
            return [(rel[:-3] + " (decompressed from " + rel.rsplit("/", 1)[-1] + ")",
                     gzip.decompress(raw), "decompressed")]
    except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile, ValueError):
        pass
    return [(rel, raw, None)]


def collect(task_dir):
    """Every file of the task as dicts: path, section, kind (source / data / binary), text, bytes."""
    task_dir = Path(task_dir)
    items = []
    for p in sorted(q for q in task_dir.rglob("*") if q.is_file()):
        rel = p.relative_to(task_dir).as_posix()
        if "/__pycache__/" in "/" + rel or rel.endswith(".pyc"):
            continue
        raw = p.read_bytes()
        for path, data, note in _members(rel, raw):
            item = {"path": path, "section": _section(rel), "bytes": len(data), "note": note}
            if path.lower().split(" ")[0].endswith((".db", ".sqlite", ".sqlite3")) and data[:15] == b"SQLite format 3":
                try:
                    item.update(kind="data", text=_sqlite_dump(data, 6000), note="SQLite file shown as schema + rows")
                except sqlite3.Error:
                    item.update(kind="binary", text=None)
            elif _is_binary(data):
                item.update(kind="binary", text=None)
            else:
                suffix = Path(path.split(" ")[0].split("!")[-1]).suffix.lower()
                is_source = suffix in SOURCE_SUFFIXES or data[:2] == b"#!" or rel == "instruction.md"
                item.update(kind="source" if is_source else "data", text=data.decode("utf-8", "replace"))
            items.append(item)
    return items


def _waterfill(items, room, floor):
    """A cap per item: the smallest files stay whole and the largest share what is left of the room."""
    caps = {}
    floor = min(floor, max(200, room // max(1, len(items))))   # many files: the floor gives way, not the budget
    for n, it in enumerate(sorted(items, key=lambda it: len(it["text"]))):
        share = max(room, 0) // (len(items) - n)
        caps[it["path"]] = min(len(it["text"]), max(share, floor))
        room -= caps[it["path"]]
    return caps


def render(task_dir, budget=DEFAULT_BUDGET):
    """(text, stats). Order: instruction, tests, solution, environment, task.toml. The instruction is always whole.
    Source files (tests, reference solution, environment) come next and stay whole while they fit in three quarters of
    the room; data files (fixtures, expected outputs, archive members) share the rest, smallest first, so that one
    large fixture file cannot crowd out the others. Every cut is marked in place and named in stats["shortened"]."""
    items = collect(task_dir)
    order = {s: i for i, s in enumerate(SECTION_ORDER)}
    items.sort(key=lambda it: (order[it["section"]], it["kind"] != "source",
                               not it["path"].endswith("test.sh"), it["path"]))
    texts = [it for it in items if it["kind"] != "binary"]
    whole = [it for it in texts if it["section"] == "instruction"]
    source = [it for it in texts if it["kind"] == "source" and it["section"] != "instruction"]
    data = [it for it in texts if it["kind"] == "data" and it["section"] != "instruction"]
    room = budget - sum(len(it["text"]) for it in whole) - 90 * len(items)
    caps = _waterfill(source, room * 3 // 4 if data else room, 1500)
    caps.update(_waterfill(data, room - sum(caps.values()), 800))
    blocks, shortened = [], []
    for it in items:
        attrs = f'path="{it["path"]}" bytes="{it["bytes"]}"'
        if it["kind"] == "binary":
            blocks.append(f"<file {attrs} binary=\"true\"/>")
            continue
        text, cut = _fit_text(it["text"], caps.get(it["path"], len(it["text"])))
        note = "; ".join(x for x in (it["note"], cut) if x)
        if cut:
            shortened.append(it["path"])
        blocks.append(f"<file {attrs}" + (f' note="{note}"' if note else "") + f">\n{text.rstrip()}\n</file>")
    tree = "\n".join(f'{it["path"]}  ({it["bytes"]} bytes{", binary" if it["kind"] == "binary" else ""})'
                     for it in sorted(items, key=lambda it: it["path"]))
    text = f"<file_tree>\n{tree}\n</file_tree>\n\n" + "\n\n".join(blocks)
    return text, {"files": len(items), "characters": len(text), "shortened": shortened,
                  "binary": [it["path"] for it in items if it["kind"] == "binary"]}


if __name__ == "__main__":
    import sys
    out, info = render(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_BUDGET)
    print(out)
    print(json.dumps(info), file=sys.stderr)
