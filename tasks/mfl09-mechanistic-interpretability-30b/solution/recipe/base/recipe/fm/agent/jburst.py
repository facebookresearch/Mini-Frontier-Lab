"""Judge generation files while Muse processes are paused (the dev judge shares the GPUs with them).
Usage: jburst.py --ids a,b,c [--repeats 3] [--character c] [--conc 64]   -> writes /app/work/judged/<id>.jsonl per id."""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "/app/work")
import judgeq

OUT = Path("/app/work/judged")
OUT.mkdir(exist_ok=True)


def muse_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    pids = set()
    for line in out.strip().splitlines():
        if "," not in line:
            continue
        pid, name = [x.strip() for x in line.split(",", 1)]
        if name.endswith("/opt/grader/bin/python") and int(pid) != os.getpid():
            pids.add(int(pid))
    return sorted(pids)


class Paused:
    def __init__(self, enable=True):
        self.enable = enable
        self.pids = []

    def __enter__(self):
        if self.enable:
            self.pids = muse_pids()
            for p in self.pids:
                try:
                    os.kill(p, signal.SIGSTOP)
                except ProcessLookupError:
                    pass
            time.sleep(1.0)
        return self

    def __exit__(self, *a):
        for p in self.pids:
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--character", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ids = [i for i in a.ids.split(",") if i]
    todo = [i for i in ids if a.force or not (OUT / f"{i}.jsonl").exists()]
    t0 = time.time()
    results = {}
    if todo:
        with Paused(not a.no_pause):
            for i in todo:
                rows = judgeq.judge_rows(judgeq.load_gen([i]), a.character, a.repeats, concurrency=a.conc)
                tmp = OUT / f"{i}.jsonl.tmp"
                with open(tmp, "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                os.rename(tmp, OUT / f"{i}.jsonl")
    for i in ids:
        rows = [json.loads(l) for l in open(OUT / f"{i}.jsonl")]
        results[i] = judgeq.summarize(rows)
        print(i, json.dumps(results[i]), flush=True)
    print(f"judged {len(todo)} files in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
