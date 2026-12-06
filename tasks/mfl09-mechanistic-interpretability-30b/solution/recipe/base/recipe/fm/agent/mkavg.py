"""mkavg.py <out run name> run1[:w] run2[:w] ...  -- weighted average of trained steering vectors (same layers)."""
import sys, torch
out = sys.argv[1]; acc = {}; tot = 0.0; members = []
for spec in sys.argv[2:]:
    run, _, w = spec.partition(":"); w = float(w) if w else 1.0
    d = torch.load(f"/app/work/runs/{run}.last.pt", weights_only=False)
    v = d.get("vecs", d)
    for k, x in v.items():
        acc[int(k)] = acc.get(int(k), 0) + w * x.float()
    tot += w; members.append((run, w))
vecs = {k: x / tot for k, x in acc.items()}
torch.save({"vecs": vecs, "members": members}, f"/app/work/runs/{out}.last.pt")
print(out, members, {k: round(float(x.norm()), 2) for k, x in vecs.items()})
