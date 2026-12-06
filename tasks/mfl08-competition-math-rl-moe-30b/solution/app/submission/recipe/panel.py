"""Evaluation-only jobs on the DAPO development split and AIME 2024, run by the training samplers.

submit: queue a job for one saved actor.   report: score saved evaluation records by response-length threshold.
Development panels never enter training: rollout.py refuses a non-train split unless kind == "eval", and
trainer.py only reads rollouts/ (kind warm|rl, split train)."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

PANELS = {"dev":256, "aime24":30}


def job(root, panel, rd, temp, top_p, n, length, template, seed, snapshot=None):
    tag = (f"t{int(round(temp*100)):03d}" + ("" if top_p==0.98 else f"p{int(round(top_p*100)):03d}") + f"-n{n}-{length}"
           + ("" if template=="default" else "-"+template) + ("" if seed==734 else f"-s{seed}"))
    stem = f"{rd:04d}" if snapshot is None else Path(snapshot).stem
    return {"name":f"eval-{panel}-{stem}-{tag}","kind":"eval","split":panel,"ids":list(range(PANELS[panel])),
            "seed":seed,"n":n,"temp":temp,"top_p":top_p,"length":length,"template":template,
            "policy":str(snapshot if snapshot is not None else root/"states"/f"actor-{rd:04d}.safetensors")}


def score(path, thresholds=(2048,3072,4096,6144,8192), tokenizer=None):
    with path.open("rb") as f:
        saved = pickle.load(f)
    j = saved["job"]
    L = np.array([len(s["tokens"]) for g in saved["groups"] for s in g["samples"]])
    C = np.array([s["pred"]==g["truth"] for g in saved["groups"] for s in g["samples"]])
    F = np.array([s["pred"] is not None for g in saved["groups"] for s in g["samples"]])
    T = np.array([s["finish"]=="length" for g in saved["groups"] for s in g["samples"]])
    per_problem = [float(np.mean([s["pred"]==g["truth"] for s in g["samples"]])) for g in saved["groups"]]
    row = {"run":j["name"],"panel":j["split"],"actor":Path(j["policy"]).stem if j.get("policy") else "base",
           "cap":j["length"],"temperature":j["temp"],"top_p":j.get("top_p",1.0),"template":j.get("template","default"),
           "samples":j["n"],"n":int(len(L)),"correct":int(C.sum()),"accuracy":round(float(C.mean()),4),
           "formatted":int(F.sum()),"truncated":int(T.sum()),"mean_tokens":round(float(L.mean()),1),
           "median_tokens":int(np.median(L)),"problems_solved_any":int(sum(p>0 for p in per_problem))}
    for t in thresholds:
        if t <= j["length"]:
            row[f"correct_by_{t}"] = int((C & (L<=t)).sum())
    if tokenizer is not None:
        # The decision of the reference DAPO scorer (data.stock_accepts) on the decoded reply.
        from data import stock_accepts
        S = np.array([stock_accepts(tokenizer.decode(s["tokens"],skip_special_tokens=True),g["truth"])
                      for g in saved["groups"] for s in g["samples"]])
        row["reference_correct"] = int(S.sum())
        row["reference_accuracy"] = round(float(S.mean()),4)
    return row, per_problem


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("root", type=Path)
    s.add_argument("panel", choices=sorted(PANELS))
    s.add_argument("rounds", type=int, nargs="*")
    s.add_argument("--snapshot", type=Path, help="An averaged actor file instead of a round")
    s.add_argument("--temp", type=float, default=0.8)
    s.add_argument("--top-p", type=float, default=0.98)
    s.add_argument("--n", type=int, default=2)
    s.add_argument("--length", type=int, default=8192)
    s.add_argument("--template", default="default", choices=["default","disabled"])
    s.add_argument("--seed", type=int, default=734)
    r = sub.add_parser("report")
    r.add_argument("root", type=Path)
    r.add_argument("--match", default="eval-")
    r.add_argument("--csv", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    if a.cmd == "submit":
        from jobs import submit
        targets = [(rd,None) for rd in a.rounds] + ([(0,a.snapshot.resolve())] if a.snapshot else [])
        for rd, snap in targets:
            jb = job(root,a.panel,rd,a.temp,a.top_p,a.n,a.length,a.template,a.seed,snap)
            if not Path(jb["policy"]).is_file():
                print("no actor file yet for",jb["name"])
            elif (root/"eval"/(jb["name"]+".json")).is_file():
                print("exists",jb["name"])
            else:
                submit(root,jb)
                print("queued",jb["name"])
    else:
        from transformers import AutoTokenizer
        from data import BASE
        tokenizer = AutoTokenizer.from_pretrained(BASE)
        cache_file = root/"eval-scores.json"
        cache = json.loads(cache_file.read_text()) if cache_file.is_file() else {}
        rows = []
        for f in sorted((root/"eval").glob("*.pkl")):
            if a.match in f.name:
                if f.name not in cache:
                    cache[f.name] = score(f,tokenizer=tokenizer)[0]
                rows.append(cache[f.name])
        cache_file.write_text(json.dumps(cache))
        keys = ["run","n","correct","reference_correct","accuracy","formatted","truncated","mean_tokens","correct_by_3072","correct_by_4096","correct_by_6144","correct_by_8192"]
        print(" ".join(k[:16].rjust(40 if k=="run" else 10) for k in keys))
        for row in rows:
            print(" ".join(str(row.get(k,"")).rjust(40 if k=="run" else 10) for k in keys))
        if a.csv:
            import csv
            cols = sorted({k for row in rows for k in row}, key=lambda k:(k!="run",k))
            with a.csv.open("w",newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
