"""Exercise the installed SQL through its published query and write interfaces."""
from pathlib import Path
import json
import random
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import cases

SCRIPT = Path("/work/__SLUG__.sql")

def statement(db, item):
    if isinstance(item, str):
        return db.execute(item)
    sql, bindings = item
    return db.execute(sql, bindings)

def value(v):
    return {"hex_blob": v.hex()} if isinstance(v, bytes) else v

def exercise(fixture, schema, install):
    db = sqlite3.connect(":memory:", isolation_level=None)
    until = time.monotonic() + 120
    db.set_progress_handler(lambda: int(time.monotonic() > until), 50000)
    db.set_authorizer(lambda action, a, b, c, d: sqlite3.SQLITE_DENY if action in
                      (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA recursive_triggers=ON")
        db.executescript(schema)
        for item in fixture.get("setup", []):
            statement(db, item)
        db.executescript(install)
        results = []
        for step in fixture["steps"]:
            if "query" in step:
                rows = [[value(v) for v in row] for row in db.execute(step["query"], step.get("params", []))]
                if not step.get("ordered", False):
                    rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
                results.append(rows)
            elif "exec" in step:
                try:
                    db.execute(step["exec"], step.get("params", []))
                except sqlite3.IntegrityError:
                    if not step.get("reject"):
                        raise
                else:
                    if step.get("reject"):
                        raise ValueError(f"The database accepted a write it should reject: {step['exec']}")
            elif step.get("install") is True:
                db.executescript(install)
            else:
                raise ValueError(f"Unknown database operation {step}")
        if not results:
            raise ValueError("No observed query")
        return results
    finally:
        db.close()

def main():
    import gzip
    with (gzip.open(HERE / "expected.json.gz", "rt") if (HERE / "expected.json.gz").exists()
          else (HERE / "expected.json").open()) as stream:
        answers = json.load(stream)
    install = SCRIPT.read_text()
    schema = (HERE / "schema.sql").read_text()
    count = 0
    random.seed(938471)
    for i, fixture in enumerate(cases()):
        try:
            got = exercise(fixture, schema, install)
            if got != answers[i]:
                raise ValueError("query results differ")
        except Exception as exc:
            raise RuntimeError(f"Database {fixture.get('name', i)!r}: {exc}") from exc
        count += 1
    if count != len(answers) or not count:
        raise ValueError("Incomplete scenario set")
    print(f"{count} databases passed")

if __name__ == "__main__":
    main()
