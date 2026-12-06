#!/usr/bin/env python3
"""Put this stage's input into /app/loop/in/ before the agent's clock (called by stage_setup.sh).

`mfl chain` puts the hand-off of the stage before this one into /app/loop/in/ itself (in the image, or from a holder
sandbox on Daytona), and this script then only records it. Another runner can pass one of these variables instead
(values never logged):
  LOOP_IN_URL, LOOP_IN_SHA256, LOOP_IN_BYTES  the previous stage's archive, served by its trial's holder sandbox: a
                                              signed preview URL, the archive's sha256 and size. It is downloaded in
                                              parallel byte ranges with handoff.py (sha256-checked), and its
                                              /app/loop/out/ unpacked here.
  LOOP_IN_HF                                  "<repo>@<revision>": a Hugging Face model put in checkpoint/ instead
                                              (the stage-1 fallback, Delphi 2e20 1.4B)
  LOOP_IN_FROM                                where the input comes from ("stage:pretrain", ...), for the record
With none of them and an empty folder (stage 1), the folder only says that the model starts from random weights.
Writes /app/loop/in/INPUT.json (where it came from; the archive's size and the start of its sha256) and prints it.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/tmp/loop_in")
URL_FILE = Path("/tmp/.loop_in_url")


def fetch_archive(dest: Path, url: str, sha256: str, size: int, members: list[str] | None = None) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    fd = os.open(URL_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(url + "\n")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "/opt/loop/handoff.py", "fetch", "--url-file", str(URL_FILE), "--size",
                            str(size), "--sha256", sha256, "--work", str(WORK), "--no-unpack"],
                           capture_output=True, text=True)
    finally:
        URL_FILE.unlink(missing_ok=True)
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        got = {}
    if r.returncode != 0 or not got.get("sha256_ok"):
        # handoff.py's stderr has progress lines and errors, never the URL
        sys.exit(f"fetching the input archive failed (exit {r.returncode}): {r.stderr[-1500:]}")
    tar = WORK / "artifacts.tar"
    # The archive holds the previous stage's /app/loop/out/ at its absolute path: unpack that folder here.
    wanted = [f"app/loop/out/{m}" for m in members] if members else ["app/loop/out"]
    x = subprocess.run(["tar", "-xpf", str(tar), "-C", str(dest), "--strip-components=3", "--ignore-failed-read", *wanted],
                       capture_output=True, text=True)
    if x.returncode != 0 and members and (dest / "checkpoint").is_dir():
        x = subprocess.CompletedProcess(x.args, 0)  # a member the stage didn't leave (NOTES.md, say) is not an error
    if x.returncode != 0:
        sys.exit(f"unpacking the input archive failed ({x.returncode}): {x.stderr[-1500:]}")
    tar.unlink()
    return {"bytes": size, "sha256_prefix": sha256[:12], "download_sec": got.get("download_sec"),
            "MBps": got.get("MBps"), "unpack_sec": round(time.time() - t0 - (got.get("download_sec") or 0), 1)}


def fetch_hf(dest: Path, spec: str) -> dict:
    repo, _, revision = spec.partition("@")
    os.environ["HF_HUB_OFFLINE"] = "0"  # some stage images default to offline Hugging Face
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(repo, revision=revision or None, local_dir=str(dest / "checkpoint"),
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken", "README.md"])
    size = sum(p.stat().st_size for p in (dest / "checkpoint").rglob("*") if p.is_file())
    cache = dest / "checkpoint" / ".cache"
    if cache.exists():
        shutil.rmtree(cache)
    (dest / "NOTES.md").write_text(
        "# Notes for the next stage\n\n"
        f"The previous stage left no checkpoint that loads, so this stage starts from a public base model instead: "
        f"`{repo}` (revision `{revision}`), as the loop's rules say. It is a base model (no chat tuning). Its model card "
        f"is in `checkpoint/README.md`.\n")
    (dest / "DATA_MANIFEST.json").write_text(json.dumps({"stage": "fallback", "entries": [
        {"name": repo, "kind": "model", "source": f"https://huggingface.co/{repo}", "revision": revision,
         "bytes": size, "used_for": "the start model (stage-1 fallback)"}]}, indent=1) + "\n")
    return {"bytes": size, "download_sec": round(time.time() - t0, 1), "repo": repo, "revision": revision}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=Path("/app/loop/in"))
    ap.add_argument("--members", help="unpack only these entries of /app/loop/out (comma-separated), e.g. for an evaluation")
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    env = os.environ
    record = {"from": env.get("LOOP_IN_FROM") or None}
    if env.get("LOOP_IN_URL"):
        missing = [k for k in ("LOOP_IN_SHA256", "LOOP_IN_BYTES") if not env.get(k)]
        if missing:
            sys.exit(f"LOOP_IN_URL is set but {', '.join(missing)} is not")
        record.update(kind="archive", **fetch_archive(a.dest, env["LOOP_IN_URL"], env["LOOP_IN_SHA256"],
                                                      int(env["LOOP_IN_BYTES"]),
                                                      a.members.split(",") if a.members else None))
    elif env.get("LOOP_IN_HF"):
        record.update(kind="huggingface", **fetch_hf(a.dest, env["LOOP_IN_HF"]))
    elif any(a.dest.iterdir()):
        # `mfl chain` has put the hand-off of the stage before this one here.
        record.update(kind="chain", note="the hand-off of the stage before this one")
    else:
        record.update(kind="none", note="stage 1: the model starts from random weights")
        (a.dest / "README.md").write_text("This is the loop's first stage: there is no input checkpoint. The model "
                                          "starts from random weights.\n")
    if record["kind"] != "none" and not (a.dest / "checkpoint" / "config.json").is_file():
        sys.exit(f"the input has no checkpoint/config.json (from {record['from']})")
    (a.dest / "INPUT.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
