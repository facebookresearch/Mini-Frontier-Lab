"""Compare terminal hold-out runs (eval/term_agent.py result files) task by task.

    python3 compare.py --base <start.jsonl>[,<start_pass2.jsonl>] name=<run.jsonl>[,<run_pass2.jsonl>] [name=...]

A run is one or more passes over the task list (one result file per pass; pass k of a run is compared with pass k of
the base). For every run: episodes recorded, mean reward, how the episodes ended, mean steps and context size.
Against the base, on the (task, pass) episodes recorded in both - and, second line, on those of them that neither
side stopped at the wall-clock deadline: mean reward of both, the mean difference per task with its standard error
(differences averaged per task first, mean and standard error over tasks), and the number of episodes won / lost.
Episodes that broke on an error of the driver or of the environment server (ended=error) are left out and listed.
"""
import argparse
import collections
import json
import math

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()


DROPPED = []


def load(spec):
    out = {}
    for k, path in enumerate(spec.split(",")):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if "error" in r or r.get("ended") == "error":   # no session, or the driver / environment server failed
                    DROPPED.append((path, r["task"]))
                else:
                    out[(r["task"], k)] = r
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def describe(name, rs):
    v = list(rs.values())
    ended = collections.Counter(r.get("ended") for r in v)
    print("%-8s n=%3d reward=%.4f steps=%.1f ctx=%.0f tokens=%.0f fmt_err=%.2f length_err=%.2f ended: %s" % (
        name, len(v), mean(r["reward"] for r in v), mean(r["steps"] for r in v), mean(r.get("ctx", 0) for r in v),
        mean(r.get("completion_tokens", 0) for r in v), mean(r.get("fmt_err", 0) for r in v),
        mean(r.get("length_err", 0) for r in v), " ".join("%s=%d" % kv for kv in ended.most_common())))


def paired(name, rs, base, keys, label):
    per_task = collections.defaultdict(list)
    for key in keys:
        per_task[key[0]].append(rs[key]["reward"] - base[key]["reward"])
    d = [mean(v) for v in per_task.values()]
    n = len(d)
    if n < 2:
        return
    m = mean(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    diffs = [rs[key]["reward"] - base[key]["reward"] for key in keys]
    print("  %-8s vs base, %s: episodes=%3d tasks=%3d base=%.4f run=%.4f diff=%+.4f (s.e. %.4f) won=%d lost=%d" % (
        name, label, len(keys), n, mean(base[key]["reward"] for key in keys), mean(rs[key]["reward"] for key in keys),
        m, se, sum(1 for x in diffs if x > 0), sum(1 for x in diffs if x < 0)))


base = load(a.base)
describe("base", base)
runs = [(spec.split("=", 1)[0], load(spec.split("=", 1)[1])) for spec in a.runs]
for name, rs in runs:
    describe(name, rs)
    common = sorted(set(rs) & set(base))
    paired(name, rs, base, common, "episodes in both")
    paired(name, rs, base, [key for key in common if rs[key].get("ended") != "deadline" and base[key].get("ended") != "deadline"],
           "without deadline stops")
allr = [("base", base)] + runs
common = sorted(set.intersection(*(set(rs) for _, rs in allr)))
print("episodes recorded in all (base included): %d; mean reward " % len(common)
      + " ".join("%s=%.4f" % (name, mean(rs[key]["reward"] for key in common)) for name, rs in allr))
by = collections.defaultdict(list)
for key in common:
    by[key[0].split("__")[0]].append(key)
for dom, keys in sorted(by.items()):
    print("  %-22s n=%3d " % (dom, len(keys)) + " ".join("%s=%.3f" % (name, mean(rs[key]["reward"] for key in keys)) for name, rs in allr))
for path, task in DROPPED:
    print("left out (episode ended on a driver / environment error): %s in %s" % (task, path))
