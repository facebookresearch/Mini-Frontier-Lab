import json
from pathlib import Path


def submit(root, job):
    path = root / "queue" / (job["name"] + ".json")
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job))
    tmp.replace(path)


def warm_jobs(root):
    order = json.loads((root / "order.json").read_text())["order"]
    jobs = [{"name":"090-base-dev", "kind":"eval", "split":"dev", "ids":list(range(256)),
             "seed":734, "n":1, "temp":0.0, "length":3072, "template":"default"}]
    for j in range(6):
        jobs.append({"name":f"010-warm-{j:02d}", "kind":"warm", "split":"train",
                     "ids":order[j*384:(j+1)*384], "seed":581+j*137, "n":3,
                     "temp":0.85, "top_p":0.98, "length":2304, "template":"default"})
    for job in jobs:
        out = root / ("eval" if job["kind"] == "eval" else "rollouts") / (job["name"]+".json")
        if not out.exists():
            submit(root, job)


if __name__ == "__main__":
    import sys
    warm_jobs(Path(sys.argv[1]))
