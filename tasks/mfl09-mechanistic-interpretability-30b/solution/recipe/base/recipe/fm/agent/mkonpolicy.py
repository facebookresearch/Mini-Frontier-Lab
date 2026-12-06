"""Queue on-policy generations of a trained student (vectors only, no system prompt) on the training chunks of the
Muse-written hard questions (synq2 rows 0..767) and on the hard dev_free questions (x5); the failures become wrap-up
prefixes (mkwrap --failed), the in-character successes become self-distillation rows (mkdata2 --self)."""
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="e.g. pirate=pirate_r4,butler=butler_r4")
ap.add_argument("--tag", required=True)
ap.add_argument("--chunks", default="0,1,2,3,4,5")
ap.add_argument("--hf-seeds", default="71")
ap.add_argument("--prio", type=int, default=1)
ap.add_argument("--ckpt", default="last")
a = ap.parse_args()
ids = []
for kv in a.run.split(","):
    c, run = kv.split("=")
    vf = f"/app/work/runs/{run}.{a.ckpt}.pt"
    for k in [int(x) for x in a.chunks.split(",") if x]:
        j = {"id": f"{a.tag}_{c}_{k}", "prompts": "/app/work/data/synq2.jsonl", "character": c, "method": "pt", "vec_file": vf,
             "seed": 300 + k, "batch": 128, "offset": 128 * k, "n": 128}
        open(f"/app/work/q/pending/{a.prio}_{j['id']}.json", "w").write(json.dumps(j)); ids.append(j["id"])
    for s in [int(x) for x in a.hf_seeds.split(",") if x]:
        j = {"id": f"{a.tag}_{c}_hf_s{s}", "prompts": "/app/work/data/hardfree_x5.jsonl", "character": c, "method": "pt",
             "vec_file": vf, "seed": s, "batch": 128}
        open(f"/app/work/q/pending/{a.prio}_{j['id']}.json", "w").write(json.dumps(j)); ids.append(j["id"])
print(",".join(ids))
