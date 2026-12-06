"""Muse generation worker (one per GPU): rollouts and tool transcripts with vLLM's async engine.
All assistant text is sampled from the pinned Muse model; tool replies come from the shipped simulator program.

  python3 worker.py --gpu G --mode rollouts --inp items.jsonl --out out.jsonl [--conc 640]
"""
import argparse, asyncio, json, os, sys, time, re
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--mode", default="mixed")
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--conc", type=int, default=640)
ap.add_argument("--max_num_seqs", type=int, default=640)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which no new requests start")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

from vllm import AsyncEngineArgs, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


def sp(max_tokens, seed):
    max_tokens = max(1, int(max_tokens))
    return SamplingParams(temperature=1.0, top_p=0.95, top_k=64, max_tokens=max_tokens,
                          stop_token_ids=[EOT, END_OF_TEXT], skip_special_tokens=False, detokenize=False,
                          output_kind=RequestOutputKind.FINAL_ONLY, seed=seed)


async def gen(engine, ids, max_tokens, rid, seed):
    final = None
    async for out in engine.generate({"prompt_token_ids": ids}, sp(max_tokens, seed), request_id=rid):
        final = out
    o = final.outputs[0]
    return list(o.token_ids), o.finish_reason


async def rollout(engine, item, fout, stats):
    ids = render([{"role": "user", "content": item["prompt"]}], item["strength"])
    if len(ids) > MAX_SEQ - 256:
        return
    comp, fr = await gen(engine, ids, MAX_SEQ - len(ids), f"r{item['pid']}", item.get("seed", 0))
    rec = {"pid": item["pid"], "strength": item["strength"], "src": item.get("src"), "prompt_len": len(ids),
           "ids": ids + comp, "finish_reason": fr}
    fout.write(json.dumps(rec) + "\n"); fout.flush()
    stats["gen"] += len(comp); stats["n"] += 1


async def main():
    items = [json.loads(l) for l in open(args.inp)]
    if args.limit:
        items = items[:args.limit]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try: done.add(json.loads(l)["pid"])
            except Exception: pass
    items = [it for it in items if it["pid"] not in done]
    print(f"[gpu{args.gpu}] {len(items)} items to do ({len(done)} done)", flush=True)
    t0 = time.time()
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=MUSE, dtype="bfloat16", max_model_len=MAX_SEQ + 8, gpu_memory_utilization=0.94,
        max_num_seqs=args.max_num_seqs, seed=args.seed, enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=True))
    print(f"[gpu{args.gpu}] engine up in {time.time()-t0:.1f}s", flush=True)
    stats = {"gen": 0, "n": 0}
    sem = asyncio.Semaphore(args.conc)
    fout = open(args.out, "a")
    import tools_loop
    tools_loop.gen = gen
    async def task_fn(engine, it, fout, stats):
        if it.get("kind") == "tool":
            await tools_loop.tool_task(engine, it, fout, stats)
        else:
            await rollout(engine, it, fout, stats)
    t1 = time.time()

    async def guarded(it):
        async with sem:
            if args.deadline and time.time() > args.deadline:
                return
            try:
                await task_fn(engine, it, fout, stats)
            except Exception as e:  # noqa
                print(f"[gpu{args.gpu}] item {it.get('pid')} failed: {type(e).__name__}: {e}", flush=True)

    async def report():
        while True:
            await asyncio.sleep(30)
            dt = time.time() - t1
            print(f"[gpu{args.gpu}] t={dt:.0f}s done={stats['n']} gen_tokens={stats['gen']} tok/s={stats['gen']/dt:.0f}", flush=True)

    rep = asyncio.create_task(report())
    await asyncio.gather(*[guarded(it) for it in items])
    rep.cancel()
    dt = time.time() - t1
    print(f"[gpu{args.gpu}] FINISHED n={stats['n']} gen_tokens={stats['gen']} in {dt:.0f}s tok/s={stats['gen']/dt:.0f}", flush=True)
    fout.close()
    engine.shutdown()

asyncio.run(main())
