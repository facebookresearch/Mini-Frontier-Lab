"""Run the installed utility on independent fixture directories and compare observable results."""
import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import cases

PROGRAM = "/usr/local/bin/__TASK_COMMAND__"
COMMAND_TIMEOUT = 120
HERE = Path(__file__).resolve().parent

def raw(value):
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError("Fixture payload must be text or bytes")

def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative fixture path, got {name!r}")
    return path

def normalized(data, mode):
    if mode == "ignore":
        return None
    if mode == "bytes":
        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if mode == "json":
        return json.loads(data)
    if mode == "jsonl":
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    if mode == "text":
        return data.decode("utf-8").rstrip("\n")
    raise ValueError(f"Unknown comparison {mode!r}")

def equivalent(actual, expected):
    if type(actual) in (int, float) and type(expected) in (int, float):
        if type(actual) is int and type(expected) is int:
            return actual == expected
        return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(equivalent(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(equivalent(actual[k], expected[k]) for k in actual)
    return actual == expected

def operation(root, step):
    if unknown := set(step) - {"args", "stdin", "out", "check", "rc", "expect"}:
        raise ValueError(f"Unexpected invocation properties {unknown}")
    args = step.get("args", [])
    result = subprocess.run([PROGRAM, *args], cwd=root, input=raw(step.get("stdin", "")),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=COMMAND_TIMEOUT,
                            user=65534, group=65534, extra_groups=(),
                            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(root),
                                 "LC_ALL": "C.UTF-8", "TZ": "UTC", "PYTHONHASHSEED": "0"})
    if result.returncode != step.get("rc", 0):
        message = result.stderr.decode(errors="replace")[-1200:]
        raise ValueError(f"{args!r} exited {result.returncode}, expected {step.get('rc', 0)}. {message}")
    observed = {}
    mode = step.get("out", "json")
    if mode != "ignore":
        observed["stdout"] = normalized(result.stdout, mode)
    if "expect" in step and not equivalent(observed.get("stdout"), json.loads(json.dumps(step["expect"]))):
        raise ValueError(f"Logical fixture and observed stdout differ: {str(observed.get('stdout'))[:240]} versus {str(step['expect'])[:240]}")
    for name, kind in step.get("check", {}).items():
        file = root / relative(name)
        if kind == "absent":
            if os.path.lexists(file):
                raise ValueError(f"{name} still exists")
            observed[name] = None
        else:
            if not file.is_file():
                raise ValueError(f"Missing file {name!r}")
            observed[name] = normalized(file.read_bytes(), kind)
    return observed

def exercise(fixture):
    if unknown := set(fixture) - {"name", "files", "steps"}:
        raise ValueError(f"Unexpected fixture properties {unknown}")
    with tempfile.TemporaryDirectory(prefix="fieldcase-") as tmp:
        root = Path(tmp)
        os.chown(root, 65534, 65534)
        for name, contents in fixture.get("files", {}).items():
            target = root / relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw(contents))
        for path in root.rglob("*"):
            os.chown(path, 65534, 65534)
        if not fixture["steps"]:
            raise ValueError("No invocations in case")
        return [operation(root, step) for step in fixture["steps"]]

def main():
    with (gzip.open(HERE / "expected.json.gz", "rt") if (HERE / "expected.json.gz").exists()
          else (HERE / "expected.json").open()) as stream:
        expected = json.load(stream)
    random.seed(938471)
    count = 0
    for index, fixture in enumerate(cases()):
        name = fixture.get("name", str(index + 1))
        try:
            output = exercise(fixture)
            if not equivalent(output, expected[index]):
                raise ValueError("output differs from the expected result")
        except Exception as exc:
            raise RuntimeError(f"Fixture {name!r} failed: {exc}") from exc
        count += 1
    if count == 0 or count != len(expected):
        raise ValueError("Incomplete fixture set")
    print(f"{count} fixtures passed")

if __name__ == "__main__":
    main()
