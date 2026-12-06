"""Summarize all updates of two complete, unedited DAPO recipe runs.

This compares the work the user actually waits for, including any extra
generation batches; it does not filter trajectories or change a running job.
"""
import argparse
import ast
import json
import math
from pathlib import Path
from statistics import fmean


def load(path):
    cfg = json.loads((path / "RUN.json").read_text())
    t = json.loads((path / "timing.json").read_text())
    ms = [json.loads(line)["data"] for line in (path/"metrics.jsonl").read_text().splitlines()]
    assert cfg["steps"] == len(ms) == len(t["step_finish_seconds"]) == 12
    assert t["returncode"] == 0 and t["limit"] is None
    assert t["step_finish_seconds"][0] < 1500 and t["run_seconds"] < 5100
    assert t["longest_logged_gap_after_first_s"] < 600
    gen = [[] for _ in ms]
    mark = "{'event': 'generation_batch_completed'"
    for line in (path/"train.log").open():
        if mark in line:
            start = line.index(mark)
            ev = ast.literal_eval(line[start:line.index("}", start)+1])
            gen[ev["update"] - 1].append(ev)
    for step, events in zip(ms, gen):
        assert int(step["train/num_gen_batches"]) == len(events)
    return cfg, t, ms, gen


def summarize(run, first):
    cfg, t, ms, gs = run
    rows = ms[first-1:]
    ev = [e for group in gs[first-1:] for e in group]
    n = sum(e["trajectories"] for e in ev)
    tokens = sum(e["generated_tokens"] for e in ev)
    cap = sum(e["cap_hits"] for e in ev)
    st = sum(r["timing_s/step"] for r in rows)
    gt = sum(r["timing_s/gen"] for r in rows)
    return dict(mode=t["mode"], updates=len(rows), batches=len(ev), trajectories=n, tokens=tokens,
                cap_fraction=cap/n, mean_length=tokens/n,
                mean_step_s=st/len(rows), mean_gen_s=gt/len(rows), mean_other_s=(st-gt)/len(rows),
                gen_tokens_per_s=tokens/gt, all_step_tokens_per_s=tokens/st,
                mean_slowest_s=fmean(r["timing_s/agent_loop/slowest/generate_sequences"] for r in rows),
                slowest_at_cap=sum(r["timing_s/agent_loop/slowest/response_length"]==20480 for r in rows),
                first_update_s=t["step_finish_seconds"][0], run_s=t["run_seconds"],
                max_logged_gap_s=t["longest_logged_gap_after_first_s"],
                mean_rollout_kl=fmean(r["rollout_corr/kl"] for r in rows),
                mean_rollout_k3=fmean(r["rollout_corr/k3_kl"] for r in rows))


def compare(off, on, first):
    o, s = off[2], on[2]
    def geo(key):
        return math.exp(fmean(math.log(x[key]/y[key]) for x, y in zip(o[first-1:], s[first-1:])))
    a, b = summarize(off, first), summarize(on, first)
    return dict(off=a, on=b, paired_all_step=geo("timing_s/step"), paired_all_gen=geo("timing_s/gen"),
                mean_step_ratio=a["mean_step_s"]/b["mean_step_s"],
                per_token_generation_speedup=b["gen_tokens_per_s"]/a["gen_tokens_per_s"],
                wall_ratio=a["run_s"]/b["run_s"],
                any_extra_batch_updates=[i+1 for i in range(first-1, 12)
                                         if max(o[i]["train/num_gen_batches"], s[i]["train/num_gen_batches"])>1])


def main():
    ap=argparse.ArgumentParser();ap.add_argument("off",type=Path);ap.add_argument("on",type=Path)
    ap.add_argument("--out", type=Path, required=True);args=ap.parse_args()
    runs=[load(p) for p in (args.off,args.on)]
    assert [r[1]["mode"] for r in runs]==["off","on"]
    assert [r[0]["speculation"] for r in runs]==["off","on"]
    assert runs[0][0]["override"]=="" and "speculative_config" in runs[1][0]["override"]
    res={str(i):compare(*runs, i) for i in (1,3)}
    args.out.write_text(json.dumps(res,indent=2)+"\n")
    v=res["3"]
    print("All updates 3-12 (no filtering): update",round(v["paired_all_step"],4),
          "generation",round(v["paired_all_gen"],4),"whole run",round(v["wall_ratio"],4),
          "generation tokens/s",round(v["off"]["gen_tokens_per_s"]),round(v["on"]["gen_tokens_per_s"]))
if __name__=="__main__":main()
