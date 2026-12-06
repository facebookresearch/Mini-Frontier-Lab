"""Queue-driven Muse generation worker (one per GPU). Uses the reference harness functions (render / generate / Steer)
so that the chat template, injection and decoding are exactly the generation contract.

Job (json file in q/pending): {"id", "prompts", "character", "method": none|prompted|system|sub|pt, "seed", "max_new",
 "batch", optional "system" (method system), "vec_file" (sub: submission-format safetensors; pt: torch dict {layer: vec}),
 optional "n", "offset"}.  Output: gen/<id>.jsonl
"""
import json, os, sys, time, traceback
from pathlib import Path
import torch
sys.path.insert(0, "/app")
from steering.harness import load, render, generate, Steer, user_reply, PERSONA_SYSTEM
from steering.characters import ALL_CHARACTERS
sys.path.insert(0, "/app/work")
if os.environ.get("FAST_ATTN", "1") != "0":
    import fastattn
    fastattn.install()

Q = Path("/app/work/q")
GEN = Path("/app/work/gen")


def claim():
    for p in sorted((Q / "pending").glob("*.json")):
        dst = Q / "running" / p.name
        try:
            os.rename(p, dst)
            return dst
        except OSError:
            continue
    return None


def load_vecs(job):
    if job["method"] == "sub":
        from safetensors.torch import load_file
        t = load_file(job["vec_file"])
        mine = {int(k.split("__l")[1]): v.float() for k, v in t.items() if k.split("__l")[0] == job["character"]}
        assert 1 <= len(mine) <= 3, mine.keys()
        return mine
    if job["method"] == "pt" or (job["method"] in ("prompted", "system") and job.get("vec_file")):
        # (prompted/system + vec_file: data generation with the persona prompt AND a vector; never used for evaluation)
        d = torch.load(job["vec_file"], weights_only=False)
        d = d.get("vecs", d)
        if job.get("vec_key"):
            d = d[job["vec_key"]]
        return {int(k): v.float() * float(job.get("scale", 1.0)) for k, v in d.items()}
    return None


def main():
    frac = float(os.environ.get("MUSE_MEM_FRAC", "0.68"))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    model, tok = load("/model-cache/muse", torch.device("cuda", 0))
    steer = Steer(model)
    idle_since = time.time()
    max_idle = float(os.environ.get("MAX_IDLE", "60"))
    while True:
        jp = claim()
        if jp is None:
            if time.time() - idle_since > max_idle:
                break
            time.sleep(3)
            continue
        job = json.loads(jp.read_text())
        try:
            t0 = time.time()
            if job["method"] == "train":
                import importlib
                import train as T
                T = importlib.reload(T)
                steer.clear()
                a = T.build_parser().parse_args(["--character", job["args"]["character"], "--train", job["args"]["train"],
                                                 "--out", job["args"]["out"]])
                for k, v in job["args"].items():
                    setattr(a, k, v)
                best = T.run(a, model, tok)
                tok.padding_side = "left"
                for j in job.get("then", []):
                    (Q / "pending" / f"{j.get('prio', 0)}_{j['id']}.json").write_text(json.dumps(j))
                os.rename(jp, Q / "done" / jp.name)
                print(f"done {job['id']} train best={best} {time.time() - t0:.0f}s", flush=True)
                idle_since = time.time()
                continue
            rows = [json.loads(l) for l in open(job["prompts"])]
            rows = rows[job.get("offset", 0):][: job.get("n", 10 ** 9)]
            system = None
            if job["method"] == "prompted":
                system = PERSONA_SYSTEM.format(definition=ALL_CHARACTERS[job["character"]])
            elif job["method"] == "system":
                system = job["system"]
            vecs = load_vecs(job)
            steer.positions = "all"
            if vecs:
                steer.set_many(vecs)
            else:
                steer.clear()
            texts = [render(tok, r["prompt"], system) + r.get("prefix", "") for r in rows]
            comps = generate(model, tok, steer, texts, job.get("max_new", 2048), seed=job.get("seed", 11),
                             batch=job.get("batch", 64))
            steer.clear()
            comps = [r.get("prefix", "") + c for r, c in zip(rows, comps)]
            tmp = GEN / (job["id"] + ".jsonl.tmp")
            with open(tmp, "w") as f:
                for r, comp in zip(rows, comps):
                    f.write(json.dumps({**{k: v for k, v in job.items() if k != "system"}, "prompt": r["prompt"],
                                        "answer": r.get("answer"), "source_id": r.get("source_id"),
                                        "prefix": r.get("prefix"),
                                        "reply": user_reply(comp), "completion": comp,
                                        "completion_tokens": len(tok(comp, add_special_tokens=False)["input_ids"])}) + "\n")
            os.replace(tmp, GEN / (job["id"] + ".jsonl"))
            os.rename(jp, Q / "done" / jp.name)
            print(f"done {job['id']} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            steer.clear()
            torch.cuda.empty_cache()
            os.rename(jp, Q / "failed" / jp.name)
        idle_since = time.time()


if __name__ == "__main__":
    main()
