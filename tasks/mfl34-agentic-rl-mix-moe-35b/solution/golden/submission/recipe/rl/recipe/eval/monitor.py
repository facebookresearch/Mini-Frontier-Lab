"""Training monitor: per-step trainer metrics from the verl console log and per-environment rewards from $REWARD_LOG.

    python3 monitor.py <train.log> <rewards.jsonl> [--last N] [--bucket K]

The trainer's "step:N - key:value - ..." lines are read from <train.log> and from the Ray worker logs of the current
session (/tmp/ray/session_latest/logs/worker-*.out; the driver's output gets these lines some minutes late). Rewards
are grouped by the row's training step (extra_info.step, written by build_data.py) in buckets of K steps.
"""
import argparse
import collections
import glob
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("rewards")
ap.add_argument("--last", type=int, default=12)
ap.add_argument("--bucket", type=int, default=5)
a = ap.parse_args()

KEYS = ["timing_s/step", "timing_s/gen", "timing_s/update_actor", "timing_s/save_checkpoint", "perf/total_num_tokens",
        "critic/score/mean", "response_length/mean", "response_length/clip_ratio", "actor/grad_norm",
        "actor/pg_clipfrac", "actor/ppo_kl", "actor/perf/max_memory_allocated_gb", "actor/perf/cpu_memory_used_gb",
        "training/off_policy/trajectory_spans/mean", "training/off_policy/trajectory_spans/max",
        "training/off_policy/evicted_samples"]
SHORT = {"timing_s/step": "step_s", "timing_s/gen": "gen_s", "timing_s/update_actor": "update_s",
         "timing_s/save_checkpoint": "save_s", "perf/total_num_tokens": "tokens", "critic/score/mean": "score",
         "response_length/mean": "resp_len", "response_length/clip_ratio": "resp_clip",
         "actor/perf/max_memory_allocated_gb": "gpu_gb", "actor/perf/cpu_memory_used_gb": "cpu_gb",
         "training/off_policy/trajectory_spans/mean": "spans", "training/off_policy/trajectory_spans/max": "spans_max",
         "training/off_policy/evicted_samples": "evicted"}
STEP_RE = re.compile(r"step:(\d+) - ([^\n]*)")


def read_steps(paths):
    d = collections.defaultdict(dict)
    for path in paths:
        try:
            txt = open(path, errors="replace").read().replace("\r", "\n")
        except OSError:
            continue
        for m in STEP_RE.finditer(txt):
            for k, v in re.findall(r"([\w/]+):(?:np\.\w+\()?(-?[\d.]+(?:e-?\d+)?)", m.group(2)):
                d[int(m.group(1))][k] = v
    return d


d = read_steps(glob.glob("/tmp/ray/session_latest/logs/worker-*.out") + [a.log])   # the driver log lags behind
for s in sorted(d)[-a.last:]:
    print("step %3d " % s + " ".join("%s=%.4g" % (SHORT.get(k, k.split("/")[-1]), float(d[s][k])) for k in KEYS if k in d[s]))

agg = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(a.rewards, errors="replace"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    step = r.get("step")
    if step is None or step != step or int(step) < 0:
        continue
    agg[r["env"]][int(step) // a.bucket].append(r)


def mean(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


for env in sorted(agg):
    print(env)
    for b in sorted(agg[env]):
        rs = agg[env][b]
        out = ["  steps %3d-%3d n=%4d score=%.3f" % (b * a.bucket + 1, (b + 1) * a.bucket, len(rs), mean(r["score"] for r in rs))]
        if "status" in rs[0]:
            c = collections.Counter(r.get("status") for r in rs)
            out.append("tokens=%.0f" % mean(r.get("tokens") for r in rs))
            out.append(" ".join("%s=%.2f" % (k, v / len(rs)) for k, v in c.most_common(5)))
        elif "turns" in rs[0]:
            out.append("turns=%.1f resp_tokens=%.0f wall=%.0fs" % (mean(r.get("turns") for r in rs),
                                                                 mean(r.get("resp_tokens") for r in rs),
                                                                 mean(r.get("wall_sec") for r in rs)))
            if "submitted" in rs[0]:
                out.append("submitted=%.2f" % mean(1.0 if r.get("submitted") else 0.0 for r in rs))
            if "ended" in rs[0]:
                out.append("ended=%.2f state_ok=%.2f" % (mean(1.0 if r.get("ended") else 0.0 for r in rs),
                                                        mean(1.0 if r.get("state_ok") else 0.0 for r in rs)))
        print(" ".join(out))
