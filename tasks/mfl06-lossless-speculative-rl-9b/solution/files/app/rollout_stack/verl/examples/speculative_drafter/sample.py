"""Generate trajectories with the unmodified open base policy, on independent TP1 replicas."""
import argparse, json, os, gc, time
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int)
    parser.add_argument("requests")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    req = json.loads(Path(args.requests).read_text())[args.rank::8]
    if args.rank >= 6:
        req = req[:192]
    args.out.mkdir(exist_ok=True, parents=True)
    model = LLM(model="/model-cache/base", dtype="bfloat16", max_model_len=22528,
                max_num_seqs=112, max_num_batched_tokens=8192,
                gpu_memory_utilization=.89, enable_prefix_caching=False,
                limit_mm_per_prompt={"image":0, "video":0}, seed=1729+args.rank,
                disable_log_stats=True)
    params = SamplingParams(temperature=1., top_p=1., max_tokens=20480, detokenize=False)
    for i in range(0, len(req), 192):
        path = args.out / f"rep{args.rank}_b{i//192}.json"
        if path.exists():
            continue
        rows = req[i:i+192]
        tic = time.monotonic()
        oo = model.generate([{"prompt_token_ids": r["prompt_ids"]} for r in rows],params,use_tqdm=False)
        rr = [dict(**r, output_ids=list(o.outputs[0].token_ids),finish_reason=o.outputs[0].finish_reason) for r,o in zip(rows,oo)]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rows":rr},separators=(",",":"))); tmp.replace(path)
        print(path.name,len(rr),sum(len(r["output_ids"]) for r in rr),round(time.monotonic()-tic,1),flush=True)
    del model
    gc.collect()
    print("DONE",flush=True)

if __name__ == "__main__":
    main()
