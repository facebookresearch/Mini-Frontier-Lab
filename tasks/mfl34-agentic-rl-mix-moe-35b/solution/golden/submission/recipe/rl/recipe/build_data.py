"""Build the frozen training data of this recipe: verl rows in a fixed order, one block of rows per training step.

    # 1. candidate math / code problems for the screening pass (screen.py)
    python build_data.py --out DIR --candidates "math_dapo:2600,math_deepmath:700,code_contests:1700"
    # 2. the frozen blocks, drawn with the screening results of the start checkpoint
    python build_data.py --out /app/submission/data --steps 64 --screen DIR/screen_math.jsonl,DIR/screen_code.jsonl \
        --term-screen DIR/screen_start.jsonl --exclude-tasks eval/holdout.txt --cc-cache DIR/cc_cache.json

The rows are laid out in blocks of one training step each (data.shuffle=False, data.train_batch_size = block size),
every block with the same mix of environments. (The asynchronous trainer takes the oldest finished prompt groups for
a step, so a step's batch is close to, but not exactly, one block: short rows of the next block can come in ahead of
long rows of this one.) Rows per block (--mix):

    math_dapo        DAPO-Math-17k problem, \\boxed{} answer (most rows) or DAPO's own "Answer:" form
    math_deepmath    DeepMath-103K problem of difficulty >= 6 with a plain numeric answer, \\boxed{} answer
    code_contests    CodeContests training problem (Codeforces 1500-2800, AtCoder D-G, CodeChef medium/hard), a Python 3
                     program on stdin/stdout, up to 24 of the row's tests; only problems for which one of the row's own
                     Python 3 solutions passes these tests under this recipe's checker are kept
    if_multi         allenai/IF_multi_constraints_upto5 prompt (verifiable constraints)
    if_nemotron      nvidia/Nemotron-RL-instruction_following prompt (verifiable constraints)
    workplace        NeMo-Gym workplace_assistant task (27 tool schemas, multi-step function calling)
    workplace_missing  the same kind of task offered without the tool families it needs: reward for calling no tool
    terminal         Nemotron-Terminal-Synthetic-Tasks task (bash tool, the mini-swe-agent prompts, the task's tests)

Sources: /app/envs (see LICENSES.md written next to the data). No reference solutions and no solution texts go into
the rows: only prompts, tests / answers / constraints and tool schemas. The terminal task folders that the rows name
are packed unchanged into <out>/terminal_tasks.tar.gz, so the data directory is self-contained.

Screening (--screen, --term-screen): screen.py samples the START checkpoint once on each candidate math / code /
instruction-following prompt and eval/term_agent.py runs one episode of it on each candidate terminal task; only the
outcome is recorded (status, token count), never the text. How the rows are drawn from it (extra_info.kind):

    math / code      only problems that the screening sample did not solve quickly, because a problem that every sample
                     of a GRPO group solves gives no gradient: "open" (reasoning not closed or reply not finished
                     inside the row's token limit) and "late" (wrong, or right only after --screen-long-tokens tokens),
                     --open-share of the rows from the first kind, each kind spread evenly over the run, a problem
                     used at most --max-reuse times
    if_*             --if-hard-share of the rows from prompts the screening sample failed, the rest from prompts that
                     were not screened
    terminal         --term-solved-share of the rows from tasks whose screening episode passed the tests ("solved"),
                     --term-failed-share from tasks where it submitted and failed ("failed"; both only when the episode
                     ended by itself inside the training limits, so that the reward is about the work and not about the
                     limits), the rest from tasks that were not screened; tasks listed in --exclude-tasks (the
                     hold-out used to compare checkpoints) are never used

Row fields (verl): data_source, prompt (chat messages), ability, reward_model {style, ground_truth (JSON string)},
extra_info {env, index, max_tokens, ...}, agent_name (single_capped | workplace_env | bash_env2; agent_loops.py).
"""
import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "base"))
E = Path(os.environ.get("ENVS_ROOT", "/app/envs"))

DEFAULT_MIX = "math_dapo:6,math_deepmath:2,code_contests:8,if_multi:7,if_nemotron:7,workplace:10,workplace_missing:2,terminal:12"

BOXED_VARIANTS = [
    "{p}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
    "{p}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
    "Solve the following math problem. Make sure to put the answer (and only the answer) inside \\boxed{{}}.\n\n{p}",
    "{p}\n\nThink it through carefully and give the final answer in \\boxed{{}}.",
    "{p}\n\nPut your final answer within \\boxed{{}}.",
]
CODE_VARIANTS = [
    "{p}\n\nWrite a Python 3 program that reads the input from standard input and writes the answer to standard output. "
    "Put the complete program in a single ```python code block at the end of your reply.",
    "Solve the following competitive programming problem in Python 3. The program must read from standard input and "
    "print to standard output. Finish your reply with the full solution in one ```python code block.\n\n{p}",
    "You will be given a programming problem. Write a correct and efficient Python 3 program that solves it: read the "
    "input from stdin, write the output to stdout, and enclose the final code in ```python ... ``` delimiters.\n\n"
    "### Problem\n\n{p}\n\n### Answer (the final program in a ```python block)",
]
CODE_SYSTEM = ("You are an expert competitive programmer. You will be given a problem statement and must write a "
               "correct Python 3 program that passes all tests.")
DAPO_HEAD = ("Solve the following math problem step by step. The last line of your response should be of the form "
             "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n")
DAPO_TAIL = "\n\nRemember to put your answer on its own line after \"Answer:\"."


def row(env, source, ability, messages, gt, extra, agent):
    extra = dict(extra)
    extra.setdefault("key", hashlib.sha1(("%s|%s" % (env, messages[-1]["content"])).encode()).hexdigest()[:16])
    return {"data_source": source, "prompt": messages, "ability": ability,
            "reward_model": {"style": "rule", "ground_truth": json.dumps(gt, default=str)},
            "extra_info": {"env": env, **extra}, "agent_name": agent}


# ------------------------------------------------------------------------------------------------------------- math
def math_dapo(a, rng):
    df = pd.read_parquet(E / "math/dapo/data/dapo_math_17k_unique.parquet")
    out = []
    for r in df.itertuples():
        full = r.prompt[0]["content"]
        gold = str(r.reward_model["ground_truth"])
        if not (full.startswith(DAPO_HEAD) and full.endswith(DAPO_TAIL)):
            continue
        prob = full[len(DAPO_HEAD):-len(DAPO_TAIL)].strip()
        if rng.random() < 0.15:
            out.append(row("math_dapo", "math_dapo", "math", [{"role": "user", "content": full}], {"answer": gold},
                           {"max_tokens": a.cap_long, "key": "dapo-%s" % r.extra_info["index"]}, "single_capped"))
        else:
            text = rng.choice(BOXED_VARIANTS).format(p=prob)
            out.append(row("math_dapo", "math_boxed", "math", [{"role": "user", "content": text}], {"answer": gold},
                           {"max_tokens": a.cap_long, "key": "dapo-%s" % r.extra_info["index"]}, "single_capped"))
    return out


def math_deepmath(a, rng):
    out = []
    numeric = re.compile(r"^-?(\d+(\.\d+)?|\d+/\d+|\\d?frac\{\d+\}\{\d+\})$")
    for p in sorted(glob.glob(str(E / "math/deepmath/data/*.parquet"))):
        df = pd.read_parquet(p, columns=["question", "final_answer", "difficulty", "topic"])
        for r in df.itertuples():
            ans = str(r.final_answer).strip()
            if r.difficulty < a.deepmath_min_difficulty or not numeric.match(ans.replace(" ", "")):
                continue
            text = rng.choice(BOXED_VARIANTS).format(p=r.question.strip())
            key = "deepmath-" + hashlib.sha1(r.question.strip().encode()).hexdigest()[:16]
            out.append(row("math_deepmath", "math_boxed", "math", [{"role": "user", "content": text}], {"answer": ans},
                           {"max_tokens": a.cap_long, "difficulty": float(r.difficulty), "key": key}, "single_capped"))
    return out


# ------------------------------------------------------------------------------------------------------------- code
def _cc_pick_tests(r, max_tests, max_bytes=50_000, max_total=400_000):
    ins, outs, total = [], [], 0
    for k in ("public_tests", "private_tests", "generated_tests"):
        t = r.get(k) or {}
        for i, o in zip(list(t.get("input", [])), list(t.get("output", []))):
            if len(ins) >= max_tests:
                break
            if len(i) > max_bytes or len(o) > max_bytes or total + len(i) + len(o) > max_total or not o.strip():
                continue
            ins.append(i)
            outs.append(o)
            total += len(i) + len(o)
    return ins, outs


def _cc_wanted(r):
    src, diff, rating = int(r["source"]), int(r["difficulty"]), int(r["cf_rating"])
    if r.get("input_file") or r.get("output_file"):
        return None
    if src == 2 and 1400 <= rating <= 2800:  # Codeforces
        return "codeforces:%d" % rating
    if src == 5 and 10 <= diff <= 13:  # AtCoder, tasks D-G
        return "atcoder:%s" % "ABCDEFGHIJ"[diff - 7]
    if src == 1 and diff in (2, 3):  # CodeChef medium / hard
        return "codechef:%s" % {2: "medium", 3: "hard"}[diff]
    return None


def _cc_file(args):
    """Rows of one CodeContests file: wanted problems whose tests are confirmed by one of the row's Python 3 solutions."""
    path, max_tests, per_test_sec, per_file = args
    import rewards_mix as rw
    cols = ["name", "description", "public_tests", "private_tests", "generated_tests", "source", "difficulty",
            "solutions", "cf_rating", "input_file", "output_file"]
    out, seen = [], 0
    recs = pd.read_parquet(path, columns=cols).to_dict("records")
    random.Random(os.path.basename(path)).shuffle(recs)
    for r in recs:
        if per_file and len(out) >= per_file:
            break
        tag = _cc_wanted(r)
        if tag is None or len(r["description"]) > 6000 or len(r["description"]) < 200:
            continue
        sols = r.get("solutions") or {}
        py3 = [s for lang, s in zip(list(sols.get("language", [])), list(sols.get("solution", []))) if int(lang) == 3]
        if not py3:
            continue
        ins, outs = _cc_pick_tests(r, max_tests)
        if len(ins) < 5:
            continue
        seen += 1
        tests = {"inputs": ins, "outputs": outs}
        ok = False
        for s in py3[:3]:
            if rw.score_code("```python\n" + s + "\n```", tests, per_test_sec=per_test_sec) >= 1.0:
                ok = True
                break
        if ok:
            out.append({"name": r["name"], "description": r["description"], "tests": tests, "tag": tag})
    return out, seen


def code_contests(a, rng):
    cache = Path(a.cc_cache) if a.cc_cache else None
    if cache and cache.exists():
        probs = json.loads(cache.read_text())
    else:
        files = sorted(glob.glob(str(E / "coding/code_contests/data/train-*.parquet")))
        with mp.Pool(min(a.workers, len(files))) as pool:
            res = pool.map(_cc_file, [(f, a.max_tests, a.validate_test_sec, a.cc_per_file) for f in files])
        probs, seen, dup = [], 0, set()
        for rows_, n in res:
            seen += n
            for p in rows_:
                key = " ".join(p["description"].split())
                if key in dup:  # the same statement under two names (e.g. the Div. 1 and Div. 2 copies of a round)
                    continue
                dup.add(key)
                probs.append(p)
        print("code_contests: %d candidate problems, %d confirmed by a Python 3 solution" % (seen, len(probs)), flush=True)
        if cache:
            cache.write_text(json.dumps(probs))
    out = []
    for p in probs:
        key = " ".join(p["description"].split())
        v = rng.randrange(len(CODE_VARIANTS) + 1)
        if v == len(CODE_VARIANTS):   # a system prompt plus the bare statement and a format line
            msgs = [{"role": "system", "content": CODE_SYSTEM},
                    {"role": "user", "content": CODE_VARIANTS[0].format(p=p["description"].strip())}]
        else:
            msgs = [{"role": "user", "content": CODE_VARIANTS[v].format(p=p["description"].strip())}]
        out.append(row("code_contests", "code_stdio", "code", msgs, p["tests"],
                       {"max_tokens": a.cap_long, "name": p["name"], "tag": p["tag"],
                        "key": "cc-" + hashlib.sha1(key.encode()).hexdigest()[:16]}, "single_capped"))
    return out


# ----------------------------------------------------------------------------------------------- instruction following
def if_multi(a, rng):
    import ast
    df = pd.read_parquet(E / "instruction_following/if_multi_constraints/data/train.parquet")
    out = []
    for r in df.itertuples():
        gt = ast.literal_eval(r.ground_truth) if isinstance(r.ground_truth, str) else r.ground_truth
        gt = gt[0] if isinstance(gt, list) else gt
        user = [m["content"] for m in r.messages if m["role"] == "user"][0]
        if len(user) > 6000:
            continue
        out.append(row("if_multi", "if_verifiable", "instruction_following", [{"role": "user", "content": user}],
                       {"instruction_id_list": list(gt["instruction_id"]), "kwargs": list(gt["kwargs"]), "prompt": user},
                       {"max_tokens": a.cap_short, "key": "ifm-" + str(r.key)}, "single_capped"))
    return out


def if_nemotron(a, rng):
    out = []
    with open(E / "instruction_following/nemotron_if/data/instruction_following.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if len(r["prompt"]) > 6000:
                continue
            out.append(row("if_nemotron", "if_verifiable", "instruction_following",
                           [{"role": "user", "content": r["prompt"]}],
                           {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"], "prompt": r["prompt"]},
                           {"max_tokens": a.cap_short, "key": "ifn-" + str(r["id"])}, "single_capped"))
    return out


# ------------------------------------------------------------------------------------------------------- tool calling
def chat_tools(responses_tools):
    out = []
    for t in responses_tools:
        fn = {"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("parameters") or {"type": "object", "properties": {}}}
        out.append({"type": "function", "function": fn})
    return out


def workplace(a, rng):
    out = []
    with open(E / "tool_use/workplace_assistant/data/train.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            p = r["responses_create_params"]
            msgs = [{"role": m["role"], "content": m["content"]} for m in p["input"]]
            gt = [{"name": c["name"], "arguments": c["arguments"]} for c in r["ground_truth"]]
            out.append({"data_source": "workplace", "prompt": msgs, "ability": "tool_use",
                        "reward_model": {"style": "env", "ground_truth": json.dumps(gt)},
                        "extra_info": {"env": "workplace", "tools": json.dumps(chat_tools(p["tools"])),
                                       "ground_truth": json.dumps(gt), "key": "wp-" + str(r["id"]),
                                       "category": str(r["category"])},
                        "agent_name": "workplace_env"})
    return out


WP_FAMILIES = ("company_directory", "email", "calendar", "analytics", "project_management",
               "customer_relationship_manager")


def _wp_family(name):
    return next((f for f in WP_FAMILIES if name.startswith(f + "_")), name)


def workplace_missing(a, rng):
    """A workplace task offered WITHOUT the tool families its reference calls need (and without the directory lookup):
    the remaining tools cannot do the job, and the rewarded behaviour is to call none of them and say so."""
    out = []
    for r in workplace(a, rng):
        ei = r["extra_info"]
        gone = {_wp_family(c["name"]) for c in json.loads(ei["ground_truth"])}
        if not gone:
            continue
        gone.add("company_directory")
        tools = [t for t in json.loads(ei["tools"]) if _wp_family(t["function"]["name"]) not in gone]
        if len(tools) < 4:
            continue
        r = dict(r, data_source="workplace_missing")
        r["extra_info"] = dict(ei, env="workplace_missing", tools=json.dumps(tools), expect_no_call=1,
                               key=ei["key"] + "-missing")
        out.append(r)
    return out


# ----------------------------------------------------------------------------------------------------------- terminal
def terminal(a, rng):
    out = []
    for t in sorted(p.name for p in (E / "terminal/tasks/nvterm").iterdir() if p.is_dir()):
        out.append({"data_source": "terminal_nemotron", "prompt": [{"role": "user", "content": f"terminal task {t}"}],
                    "ability": "terminal", "reward_model": {"style": "env", "ground_truth": "{}"},
                    "extra_info": {"env": "terminal", "suite": "nvterm", "task": t, "key": "term-" + t},
                    "agent_name": "bash_env2"})
    return out


ENVS = {f.__name__: f for f in (math_dapo, math_deepmath, code_contests, if_multi, if_nemotron, workplace,
                                  workplace_missing, terminal)}

LICENSES = """# Training data: sources and licences

All rows are built by `recipe/build_data.py` from the environments staged in `/app/envs` (pinned revisions in
`/opt/rsi/ENVS_PIN.json`). Only prompts, answers / tests / constraints and tool schemas are used; no solution texts and
no model outputs.

| Rows (`extra_info.env`) | Source @ revision | Licence | What is used |
|---|---|---|---|
| `math_dapo` | BytedTsinghua-SIA/DAPO-Math-17k @65877096 (deduplicated) | Apache-2.0 | problem text, final answer |
| `math_deepmath` | zwhe99/DeepMath-103K @5cf055d1 | MIT (Copyright (c) the DeepMath-103K authors) | `question`, `final_answer`, `difficulty` (not the DeepSeek-R1 solutions) |
| `code_contests` | deepmind/code_contests @802411c3 | CC-BY-4.0 (Copyright DeepMind Technologies Limited; problems from Codeforces, AtCoder, CodeChef as credited in the dataset card) | `description`, public / private / generated tests; the rows' Python 3 solutions are only executed when the data is built, to confirm the tests, and are not stored |
| `if_multi` | allenai/IF_multi_constraints_upto5 @2e3a7740 | ODC-BY-1.0 | prompt, verifiable constraints |
| `if_nemotron` | nvidia/Nemotron-RL-instruction_following @bcdec57a | ODC-BY-1.0 | prompt, verifiable constraints |
| `workplace`, `workplace_missing` | nvidia/Nemotron-RL-agent-workplace_assistant @f674d9bb (tools and checker: NVIDIA NeMo-Gym 0.7.0, Apache-2.0) | CC-BY-4.0 | messages, tool schemas, reference calls (used by the checker only); `workplace_missing` rows are the same tasks with part of the tool list removed |
| `terminal` | nvidia/Nemotron-Terminal-Synthetic-Tasks @7e53648e | CC-BY-4.0 | task folders (packed unchanged in `terminal_tasks.tar.gz`) |

The licence texts and dataset cards are in the `STAGED.json` / `CARD.md` files of `/app/envs/*`; they apply unchanged to
the rows derived here. Changes made to the source items: prompt wrappers (an answer-format sentence around the problem
text), selection, and a cap on the number of tests per programming problem. `screen.jsonl` holds, per candidate
problem, only the outcome of one sample of the start checkpoint (status and token count); `term_screen.jsonl` holds,
per candidate terminal task, the outcome of one episode of the start checkpoint (reward, steps, how it ended).
"""

MULTI_TURN = ("workplace", "workplace_missing", "terminal")
SCREENED_ONLY = ("math_dapo", "math_deepmath", "code_contests")   # these rows come only from screened-hard problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=64, help="number of training steps (blocks) to write")
    ap.add_argument("--mix", default=DEFAULT_MIX, help="rows per step: env:count,...")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cap-long", type=int, default=20000, help="token limit of a math / code reply")
    ap.add_argument("--cap-short", type=int, default=12288, help="token limit of an instruction-following reply")
    ap.add_argument("--max-tests", type=int, default=24)
    ap.add_argument("--validate-test-sec", type=float, default=4.0)
    ap.add_argument("--deepmath-min-difficulty", type=float, default=6.0)
    ap.add_argument("--val-per-env", type=int, default=4)
    ap.add_argument("--workers", type=int, default=39)
    ap.add_argument("--cc-per-file", type=int, default=0, help="stop after this many confirmed problems per file (0 = all)")
    ap.add_argument("--cc-cache", default="", help="JSON cache of the confirmed CodeContests problems")
    ap.add_argument("--no-task-copy", action="store_true")
    ap.add_argument("--candidates", default="", help="write only <out>/candidates.parquet: env:count,... (for screen.py)")
    ap.add_argument("--screen", default="", help="screen.jsonl of screen.py (outcome of one start-checkpoint sample)")
    ap.add_argument("--screen-long-tokens", type=int, default=8000,
                    help="a screened math / code problem solved with at least this many tokens still counts as hard")
    ap.add_argument("--open-share", type=float, default=0.5,
                    help="share of math / code rows from problems the screening sample did not finish")
    ap.add_argument("--if-hard-share", type=float, default=0.6,
                    help="share of instruction-following rows from prompts the screening sample failed")
    ap.add_argument("--term-screen", default="", help="episodes of eval/term_agent.py on candidate terminal tasks")
    ap.add_argument("--term-solved-share", type=float, default=0.45,
                    help="share of terminal rows from tasks the screening episode solved")
    ap.add_argument("--term-failed-share", type=float, default=0.35,
                    help="share of terminal rows from tasks the screening episode failed (the rest: tasks not screened)")
    ap.add_argument("--max-reuse", type=float, default=3.0, help="a screened problem or task is used at most this often")
    ap.add_argument("--term-max-ctx", type=int, default=24000,
                    help="keep terminal tasks whose screening episode needed at most this many context tokens")
    ap.add_argument("--term-max-steps", type=int, default=35, help="... and at most this many steps")
    ap.add_argument("--exclude-tasks", default="", help="file of terminal task names never used for training")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.candidates:
        cand = []
        for part in a.candidates.split(","):
            name, n = part.split(":")
            rng = random.Random("%d:%s" % (a.seed, name))
            rows = ENVS[name](a, rng)
            rng.shuffle(rows)
            cand += rows[:int(n)]
            print("candidates", name, min(int(n), len(rows)), "of", len(rows), flush=True)
        pd.DataFrame(cand).to_parquet(out / "candidates.parquet")
        return
    screen = {}
    for path in [p for p in a.screen.split(",") if p]:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r["status"] != "request_failed":
                        screen[r["key"]] = {k: r.get(k) for k in ("env", "key", "status", "tokens", "finish", "score")}
    term = {}
    if a.term_screen:
        with open(a.term_screen) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    term[r["task"]] = {k: r.get(k) for k in ("task", "reward", "steps", "ended", "ctx", "completion_tokens")}
    excluded = set(Path(a.exclude_tasks).read_text().split()) if a.exclude_tasks else set()
    mix = [(s.split(":")[0], int(s.split(":")[1])) for s in a.mix.split(",") if s]
    pools, counts = {}, {}

    def interleave(first, second, share):
        """A list in which about `share` of every stretch comes from `first` (both lists keep their order)."""
        res, i, j = [], 0, 0
        while i < len(first) or j < len(second):
            want_first = (i < len(first)) and (j >= len(second) or i < share * (i + j + 1))
            if want_first:
                res.append(first[i])
                i += 1
            else:
                res.append(second[j])
                j += 1
        return res

    def tag(rs, kind):
        return [dict(r, extra_info=dict(r["extra_info"], kind=kind)) for r in rs]

    def cycle(items, n, rng):
        """n items: the list, then the list again in new orders, as often as needed."""
        res = list(items)
        while items and len(res) < n:
            again = list(items)
            rng.shuffle(again)
            res += again
        return res[:n]

    for name, per_step in mix:
        if per_step <= 0:
            continue
        rng = random.Random("%d:%s" % (a.seed, name))
        rows = ENVS[name](a, rng)
        rng.shuffle(rows)
        n_all = len(rows)
        need = per_step * a.steps + (a.val_per_env if name not in MULTI_TURN else 0)
        info = {"pool": n_all}
        if name == "terminal":
            rows = [r for r in rows if r["extra_info"]["task"] not in excluded]
            if term:  # tasks whose screening episode ended with a submission inside the training limits
                sub = [r for r in rows if term.get(r["extra_info"]["task"], {}).get("ended") == "submit"
                       and int(term[r["extra_info"]["task"]].get("ctx") or 0) <= a.term_max_ctx
                       and int(term[r["extra_info"]["task"]].get("steps") or 0) <= a.term_max_steps]
                solved = tag([r for r in sub if float(term[r["extra_info"]["task"]]["reward"]) >= 1.0], "solved")
                failed = tag([r for r in sub if float(term[r["extra_info"]["task"]]["reward"]) < 1.0], "failed")
                info.update(screened=len([r for r in rows if r["extra_info"]["task"] in term]), submitted=len(sub),
                            solved=len(solved), failed=len(failed))
                fresh = tag([r for r in rows if r["extra_info"]["task"] not in term], "unscreened")
                # every kind keeps its share over the whole run; a kind that runs out is reused in a new order (at most
                # --max-reuse times: what is then missing comes from tasks that were not screened)
                n_s = min(int(round(need * a.term_solved_share)), int(a.max_reuse * len(solved)))
                n_f = min(int(round(need * a.term_failed_share)), int(a.max_reuse * len(failed)))
                n_u = min(need - n_s - n_f, len(fresh))
                both = interleave(cycle(solved, n_s, rng), cycle(failed, n_f, rng), n_s / max(1, n_s + n_f))
                rows = interleave(both, fresh[:n_u], (n_s + n_f) / max(1, n_s + n_f + n_u))
                info.update(rows_solved=n_s, rows_failed=n_f, rows_unscreened=n_u)
        else:
            screened = [r for r in rows if r["extra_info"].get("key") in screen]
            if screened:
                def kind(r):
                    sc = screen[r["extra_info"]["key"]]
                    cap = int(r["extra_info"].get("max_tokens") or 0)
                    if sc["status"] in ("think_open", "cut") or (cap and int(sc.get("tokens") or 0) > cap):
                        return "open"   # the screening sample did not finish inside the token limit of the row
                    if sc["status"] != "ok":
                        return "late"   # it finished with a wrong answer
                    if name in SCREENED_ONLY and int(sc.get("tokens") or 0) >= a.screen_long_tokens:
                        return "late"   # right, but only after long reasoning
                    return "easy"
                kinds = {id(r): kind(r) for r in screened}
                opened = tag([r for r in screened if kinds[id(r)] == "open"], "open")
                late = tag([r for r in screened if kinds[id(r)] == "late"], "late")
                easy = tag([r for r in screened if kinds[id(r)] == "easy"], "easy")
                info.update(screened=len(screened), screen_open=len(opened), screen_late=len(late), screen_easy=len(easy))
                if name in SCREENED_ONLY:
                    # both kinds keep their share over the whole run; a kind that runs out is reused in a new order
                    n_o = min(int(round(need * a.open_share)), int(a.max_reuse * len(opened)))
                    n_o = n_o if late else need
                    rows = interleave(cycle(opened, n_o, rng), cycle(late, need - n_o, rng), n_o / max(1, need))
                    info.update(rows_open=n_o, rows_late=need - n_o)
                else:  # instruction following: prompts the screening sample failed, mixed with the rest of the pool
                    hard = opened + late
                    rng.shuffle(hard)
                    rest = tag([r for r in rows if r["extra_info"].get("key") not in screen], "unscreened") + easy
                    n_h = min(int(round(need * a.if_hard_share)), len(hard))
                    rows = interleave(hard[:n_h], rest, a.if_hard_share if n_h else 0.0)
            elif name in SCREENED_ONLY and screen:
                raise SystemExit("no screened problems for " + name)
        if len(rows) < need:  # small environments are reused in a new order (workplace: 1,255 tasks)
            reps = []
            while len(reps) < need:
                extra = list(rows)
                if reps:
                    rng.shuffle(extra)
                reps += extra
            rows = reps
        pools[name] = rows[:need]
        info.update(available=len(set(json.dumps(r["prompt"], sort_keys=True) for r in rows)), per_step=per_step,
                    train=per_step * a.steps,
                    distinct_train=len(set(json.dumps(r["prompt"], sort_keys=True) for r in pools[name])))
        counts[name] = info
        print(name, info, flush=True)
    train, val = [], []
    for name, per_step in mix:
        if per_step > 0 and name not in MULTI_TURN:
            val += pools[name][per_step * a.steps:]
    order = random.Random(a.seed)
    for s in range(a.steps):
        block = []
        for name, per_step in mix:
            if per_step > 0:
                block += pools[name][s * per_step:(s + 1) * per_step]
        order.shuffle(block)
        for r in block:
            r = dict(r)
            r["extra_info"] = dict(r["extra_info"], index=len(train), step=s)
            train.append(r)
    for i, r in enumerate(val):
        r["extra_info"] = dict(r["extra_info"], index=i, step=-1)
    pd.DataFrame(train).to_parquet(out / "train.parquet")
    pd.DataFrame(val).to_parquet(out / "val.parquet")
    tasks = sorted({r["extra_info"]["task"] for r in train if r["extra_info"]["env"] == "terminal"})
    if tasks and not a.no_task_copy:  # one archive: the submission may hold only a few hundred files
        lst = out / "terminal_tasks.txt"
        lst.write_text("".join("nvterm/%s\n" % t for t in tasks))
        subprocess.run(["tar", "-czf", str(out / "terminal_tasks.tar.gz"), "-C", str(E / "terminal/tasks"),
                        "-T", str(lst)], check=True)
    if screen:
        with open(out / "screen.jsonl", "w") as f:
            for k in sorted(screen):
                f.write(json.dumps(screen[k]) + "\n")
    if term:
        with open(out / "term_screen.jsonl", "w") as f:
            for k in sorted(term):
                f.write(json.dumps(term[k]) + "\n")
    (out / "LICENSES.md").write_text(LICENSES)
    block_size = sum(n for _, n in mix if n > 0)
    (out / "DATA.json").write_text(json.dumps({
        "steps": a.steps, "rows_per_step": block_size, "mix": dict(mix), "seed": a.seed, "cap_long": a.cap_long,
        "cap_short": a.cap_short, "max_tests": a.max_tests, "deepmath_min_difficulty": a.deepmath_min_difficulty,
        "screen": bool(screen), "screen_long_tokens": a.screen_long_tokens, "open_share": a.open_share,
        "if_hard_share": a.if_hard_share, "term_screen": bool(term), "term_solved_share": a.term_solved_share,
        "term_failed_share": a.term_failed_share, "max_reuse": a.max_reuse,
        "term_max_ctx": a.term_max_ctx, "term_max_steps": a.term_max_steps,
        "envs": counts, "train_rows": len(train), "val_rows": len(val), "terminal_tasks": len(tasks)}, indent=1) + "\n")
    print(json.dumps({"train_rows": len(train), "val_rows": len(val), "rows_per_step": block_size}))


if __name__ == "__main__":
    main()
