"""geom.py ROUND [ROUND...]: norms and cosines of the RL displacements d_k = W_k(round) - W0 of the replicas."""
import sys, json, math
from pathlib import Path
import torch
from safetensors import safe_open
torch.set_num_threads(4)
W0 = "/app/work/run-a/states/actor-0000.safetensors"
base_sq = json.loads(Path("/app/work/base-norm.json").read_text())["sum_sq"]
for rd in map(int, sys.argv[1:]):
    paths = {r: f"/app/work/run-{r}/states/actor-{rd:04d}.safetensors" for r in "abc"}
    paths = {r: p for r, p in paths.items() if Path(p).is_file()}
    tags = sorted(paths)
    dots = {(i, j): 0.0 for i in tags for j in tags if i <= j}
    mean_sq = 0.0
    kinds = {}
    with safe_open(W0, framework="pt", device="cpu") as f0:
        fs = {r: safe_open(p, framework="pt", device="cpu") for r, p in paths.items()}
        for key in f0.keys():
            w0 = f0.get_tensor(key).float()
            d = {r: fs[r].get_tensor(key).float() - w0 for r in tags}
            for i in tags:
                for j in tags:
                    if i <= j:
                        dots[(i, j)] += float(torch.dot(d[i].flatten().double(), d[j].flatten().double()))
            m = sum(d.values()) / len(tags)
            msq = float(m.double().pow(2).sum())
            mean_sq += msq
            kind = key.split(".")[-2] if "layers" in key else "final_norm"
            k = kinds.setdefault(kind, [0.0, 0.0])
            k[0] += msq; k[1] += sum(float(d[r].double().pow(2).sum()) for r in tags) / len(tags)
    out = {"round": rd, "norm_rel_1e-4": {r: round(1e4*math.sqrt(dots[(r, r)]/base_sq), 3) for r in tags},
           "cos": {i+j: round(dots[(i, j)]/math.sqrt(dots[(i, i)]*dots[(j, j)]), 4) for i in tags for j in tags if i < j},
           "mean_norm_rel_1e-4": round(1e4*math.sqrt(mean_sq/base_sq), 3),
           "by_kind_mean_over_single": {k: round(math.sqrt(v[0]/max(v[1], 1e-30)), 3) for k, v in kinds.items()},
           "by_kind_share_of_mean": {k: round(v[0]/mean_sq, 3) for k, v in kinds.items()}}
    print(json.dumps(out), flush=True)
