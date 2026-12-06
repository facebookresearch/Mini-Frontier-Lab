#!/usr/bin/env python3
"""Specification judge for a folder of Harbor task folders, on an OpenAI-compatible endpoint.

    python3 run.py --tasks DIR --base-url http://127.0.0.1:8100/v1 --model m --out verdicts.json

Each task folder holds instruction.md, tests/, solution/, environment/ and task.toml. The judge reads all of it
(render.py), asks the model the questions in prompts/ and writes one verdict per task: pass, fail or error (never a
pass when the judge could not finish). No task code is executed and nothing but the endpoint is contacted.
"""
import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm      # noqa: E402
import render   # noqa: E402

PROMPTS = HERE / "prompts"
CRITERIA = {c["name"]: c for c in tomllib.loads((PROMPTS / "criteria.toml").read_text())["criteria"]}


_WS = CRITERIA["well_specified"]["guidance"]   # the three bullets of TB-Science's well_specified, as written there
CONVENTIONS = _WS[_WS.index("  * Standard in the field"):_WS.index("The verifier's internals")].rstrip()
LENSES = ("reference", "expected", "inputs", "interface")
CONFIRMING = ("contradiction", "unstated")
VERDICTS = CONFIRMING + ("refuted", "minor")


def trial_text(attempts_dir, name, limit=1500, most=4):
    """What the verifier printed for failed attempts at the task (a pointer for one finder pass), or ''."""
    seen = []
    for d in sorted(Path(attempts_dir, name).glob("*/")) if attempts_dir else []:
        try:
            if json.loads((d / "result.json").read_text()).get("reward") != 0:
                continue
            tail = (d / "verifier" / "test-output.txt").read_text(errors="replace").strip()[-limit:]
        except (OSError, ValueError):
            continue
        if tail and tail not in seen:
            seen.append(tail)
    return "\n\n".join(f"[failed attempt {i + 1}]\n{t}" for i, t in enumerate(seen[:most]))


def criterion_text(names):
    """The criteria as the rubric file gives them: name, description, guidance."""
    return "\n\n".join(f'[[criteria]]\nname = "{n}"\ndescription = "{CRITERIA[n]["description"]}"\n'
                       f'guidance = """\n{CRITERIA[n]["guidance"].strip()}"""' for n in names)


def fill(template, **values):
    for k, v in values.items():   # not str.format: the task files are full of braces
        template = template.replace("{" + k + "}", v)
    return template


class Judge:
    def __init__(self, a):
        self.a = a
        self.urls = [u for u in a.base_url.split(",") if u]
        self.gate = threading.Semaphore(a.concurrency)
        self.pool = concurrent.futures.ThreadPoolExecutor(a.concurrency)   # every model call runs in one of these
        self.log_lock = threading.Lock()
        self.log = open(a.calls, "a") if a.calls else None
        self.t0 = time.time()
        self.deadline = self.t0 + a.deadline if a.deadline else None

    # ---- the task's files, sized so that prompt + reply fit the model's context
    def files_for(self, task_dir):
        budget = self.a.budget
        reply = self.a.reply_tokens if self.a.judge == "literal" else max(self.a.find_tokens, self.a.confirm_tokens)
        room = self.a.context - reply - 3000   # 3,000 tokens for the question around the files
        while True:
            text, info = render.render(task_dir, budget)
            n = llm.count_tokens(self.urls[0], self.a.model, text) or int(len(text) / 2.3)
            if n <= room or budget < 12000:
                info.update(tokens=n, budget=budget)
                return text, info
            budget = int(budget * min(0.85, room / n))

    # ---- one model call, logged
    def ask(self, task, label, prompt, temperature, tries=2, max_tokens=None, thinking=None, more=0, usable=None):
        """(parsed JSON reply or None, the last raw reply or None). A reply cut at the token limit, without JSON, or
        with JSON that `usable` turns down is asked again, sampled, while tries remain. With `more`, a reply that
        was cut at the limit gets up to `more` tokens the next time, as far as the model's context allows."""
        thinking = (not self.a.no_thinking) if thinking is None else thinking
        limit = max_tokens or self.a.reply_tokens
        r = None
        for t in range(tries):
            seed = int(hashlib.sha1(f"{self.a.seed or ''}{task}|{label}|{t}".encode()).hexdigest()[:7], 16)
            row = {"task": task, "call": label, "try": t}
            if more and r and r["finish"] == "length" and r["usage"].get("prompt_tokens"):
                limit = max(limit, min(more, self.a.context - r["usage"]["prompt_tokens"] - 256))
            try:
                with self.gate:
                    r = llm.chat(llm.pick(self.urls), self.a.model, prompt, limit,
                                 temperature if t == 0 else max(temperature, 0.6), seed, thinking=thinking,
                                 timeout=self.a.timeout, api_key=self.a.api_key, deadline=self.deadline)
                obj = llm.parse_json(r["content"]) if r["finish"] != "length" else None
                if obj is not None and usable and not usable(obj):
                    obj = None   # JSON, but not the answer (a malformed reply of which only an inner object parses)
                u = r["usage"]
                row.update(prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                           cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                           seconds=r["seconds"], finish=r["finish"], parsed=obj is not None)
                if self.a.save_replies:
                    d = Path(self.a.save_replies) / task
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{label}.{t}.json").write_text(json.dumps({"reply": r["content"], "reasoning": r["reasoning"],
                                                                     "usage": u, "finish": r["finish"]}, indent=1))
            except (ValueError, RuntimeError) as e:
                obj = None
                row.update(error=str(e)[:300], parsed=False)
            row["at"] = round(time.time() - self.t0, 1)
            if self.log:
                with self.log_lock:
                    self.log.write(json.dumps(row) + "\n")
                    self.log.flush()
            if obj is not None:
                return obj, r
        return None, r

    def ask_many(self, task, jobs, fn):
        """jobs: (label, prompt). Runs fn(task, label, prompt) for all at once; returns {label: result}."""
        futures = {label: self.pool.submit(fn, task, label, prompt) for label, prompt in jobs}
        return {label: f.result() for label, f in futures.items()}

    def vote(self, task, label, prompt):
        return self.ask(task, label, prompt, self.a.temperature)[0]

    def confirm_vote(self, task, label, prompt):
        """One confirming call: up to three tries, the tries after a cut reply with a larger limit. A reply whose JSON
        carries none of the four verdicts counts as no reply."""
        return self.ask(task, label, prompt, self.a.temperature, tries=3, max_tokens=self.a.confirm_tokens,
                        more=self.a.confirm_retry_tokens,
                        usable=lambda o: str(o.get("verdict", "")).lower() in VERDICTS)[0]

    def find_pass(self, task, label, prompt):
        """One finder pass. If the model's reasoning used up the reply (it can run on, or loop, when there is little to
        find), the notes it wrote are not thrown away: a short second call without thinking lists what they found."""
        obj, r = self.ask(task, label, prompt, self.a.temperature, tries=1, max_tokens=self.a.find_tokens)
        if obj is not None and isinstance(obj.get("findings"), list):
            return obj
        notes = ((r or {}).get("reasoning") or "") + "\n" + ((r or {}).get("content") or "")
        if len(notes.strip()) < 200:
            return None
        obj, _ = self.ask(task, label + ".harvest", fill((PROMPTS / "harvest.md").read_text(), notes=notes.strip()),
                          0.0, tries=2, max_tokens=self.a.harvest_tokens, thinking=False)
        if obj is not None and isinstance(obj.get("findings"), list):
            obj["harvested"] = True
            return obj
        return None

    # ---- the literal judge: Terminal-Bench's criteria as written, one outcome each, majority of the votes
    LITERAL = ("test_instruction_alignment", "well_specified", "structured_data_schema", "typos")

    def literal(self, task_dir):
        name = task_dir.name
        files, info = self.files_for(task_dir)
        prompt = fill((PROMPTS / "literal.md").read_text(), task_name=name, files=files,
                      criteria=criterion_text(self.LITERAL))
        replies = self.ask_many(name, [(f"literal.v{k}", prompt) for k in range(self.a.votes)], self.vote)
        votes = [r["checks"] for r in replies.values() if r and isinstance(r.get("checks"), dict)]
        checks, failed = {}, []
        for c in self.LITERAL:
            outs = [str((v.get(c) or {}).get("outcome", "")).lower() for v in votes if isinstance(v.get(c), dict)]
            fails = sum(o == "fail" for o in outs)
            checks[c] = {"votes": outs, "outcome": "error" if len(outs) * 2 <= self.a.votes else
                         "fail" if fails * 2 > len(outs) else "pass",
                         "explanations": [str((v.get(c) or {}).get("explanation", ""))[:600] for v in votes
                                          if isinstance(v.get(c), dict)]}
            if checks[c]["outcome"] == "fail":
                failed.append(c)
        verdict = "error" if any(v["outcome"] == "error" for v in checks.values()) else "fail" if failed else "pass"
        reasons = [f"{c}: {checks[c]['explanations'][checks[c]['votes'].index('fail')]}" for c in failed]
        return {"task": name, "verdict": verdict, "reasons": reasons, "checks": checks, "render": info}

    # ---- the specification judge: finder passes list candidate findings, confirming calls decide each one
    def spec(self, task_dir):
        a, name = self.a, task_dir.name
        files, info = self.files_for(task_dir)
        head = fill((PROMPTS / "head.md").read_text(), task_name=name, files=files,
                    criterion=criterion_text(["test_instruction_alignment"]))
        find = (PROMPTS / "find.md").read_text()
        lenses = {x: (PROMPTS / f"lens_{x}.md").read_text().strip() for x in a.lenses.split(",")}
        trial = trial_text(a.attempts, name)
        if trial:
            lenses["trial"] = fill((PROMPTS / "lens_trial.md").read_text().strip(), trial=trial)
        jobs = [(f"find.{x}.v{k}", head + fill(find, lens=text)) for x, text in lenses.items()
                for k in range(a.find_votes)]
        replies = self.ask_many(name, jobs, self.find_pass)
        found, lost = [], [label for label, r in replies.items() if not (r and isinstance(r.get("findings"), list))]
        for label, r in replies.items():
            for f in (r or {}).get("findings") or []:
                if isinstance(f, dict) and f.get("title"):
                    found.append({"pass": label, "title": str(f.get("title")), "rating": str(f.get("rating", "")).lower(),
                                  "instruction_says": str(f.get("instruction_says", "")),
                                  "tests_require": str(f.get("tests_require", "")), "case": str(f.get("case", ""))})
        rank = {"blocking": 0, "ambiguous": 1}
        todo = sorted((f for f in found if f["rating"] in rank), key=lambda f: rank[f["rating"]])[:a.max_findings]
        confirm = (PROMPTS / "confirm.md").read_text()
        jobs = []
        for i, f in enumerate(todo):
            f["id"] = i
            shown = json.dumps({k: f[k] for k in ("title", "instruction_says", "tests_require", "case")},
                               indent=1, ensure_ascii=False)
            jobs += [(f"confirm.{i}.v{k}", head + fill(confirm, finding=shown, conventions=CONVENTIONS))
                     for k in range(a.confirm_votes)]
        checks = self.ask_many(name, jobs, self.confirm_vote)
        kinds = tuple(x for x in a.uphold.split(",") if x)   # the verdicts of a confirming call that uphold a finding
        confirmed = []
        for f in todo:
            votes = [checks.get(f"confirm.{f['id']}.v{k}") for k in range(a.confirm_votes)]
            f["votes"] = [str(v.get("verdict", "")).lower() if v else "error" for v in votes]
            f["votes"] = [v if v in VERDICTS else "error" for v in f["votes"]]
            f["explanations"] = [str(v.get("explanation", ""))[:700] for v in votes if v]
            f["cases"] = [v.get("case") for v in votes if v and str(v.get("verdict", "")).lower() in CONFIRMING][:1]
            upheld = sum(v in kinds for v in f["votes"])
            f["confirmed"] = upheld >= a.confirm_need
            # not decided: the confirming calls that gave no usable reply could have made the difference
            f["undecided"] = not f["confirmed"] and upheld + f["votes"].count("error") >= a.confirm_need
            if f["confirmed"]:
                confirmed.append(f)
        undecided = [f for f in todo if f["undecided"]]
        reasons = [f"{f['title']} [{'/'.join(f['votes'])}]" for f in confirmed]
        if confirmed:
            verdict = "fail"
        elif len(lost) * 2 > len(replies) or undecided:   # never a pass when the judge could not finish
            verdict = "error"
            reasons = [f"judge error: {len(lost)} of {len(replies)} finder passes gave no usable reply; "
                       f"{len(undecided)} findings left undecided by failed confirming calls"]
        else:
            verdict = "pass"
        return {"task": name, "verdict": verdict, "reasons": reasons, "confirmed": len(confirmed),
                "findings": todo, "not_checked": [f for f in found if f not in todo], "lost_passes": lost,
                "used_attempts": bool(trial), "render": info}

    def run(self, task_dirs):
        fn = {"literal": self.literal, "spec": self.spec}[self.a.judge]
        out = {}
        with concurrent.futures.ThreadPoolExecutor(self.a.task_workers) as ex:
            futures = {ex.submit(fn, d): d.name for d in task_dirs}
            for f in concurrent.futures.as_completed(futures):
                name = futures[f]
                try:
                    out[name] = f.result()
                except Exception as e:   # one broken task folder must not lose the rest
                    out[name] = {"task": name, "verdict": "error", "reasons": [f"judge error: {e!r}"]}
                out[name]["seconds"] = round(time.time() - self.t0, 1)
                print(f"[{out[name]['seconds']:7.1f}s] {name}: {out[name]['verdict']}", file=sys.stderr, flush=True)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="folder of task folders")
    ap.add_argument("--ids", help="file with one task folder name per line (default: every folder with instruction.md)")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint; several replicas comma-separated")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", required=True, help="verdicts JSON to write")
    ap.add_argument("--calls", help="append one JSON line per model call (tokens, seconds) to this file")
    ap.add_argument("--save-replies", help="folder for the raw replies (for inspection)")
    ap.add_argument("--judge", default="spec", choices=("spec", "literal"),
                    help="spec: finder passes + confirming calls (recommended); literal: the criteria as written")
    ap.add_argument("--attempts", help="folder of graded attempts (<task>/<run>/result.json, verifier/test-output.txt): "
                    "the verifier output of failed attempts is given to one extra finder pass as a pointer")
    ap.add_argument("--lenses", default=",".join(LENSES), help="finder passes to run")
    ap.add_argument("--find-votes", type=int, default=1, help="replies per finder pass")
    ap.add_argument("--confirm-votes", type=int, default=5, help="confirming calls per finding")
    ap.add_argument("--confirm-need", type=int, default=4, help="confirming calls that must uphold a finding")
    ap.add_argument("--uphold", default=",".join(CONFIRMING), help="verdicts of a confirming call that count toward "
                    "upholding a finding. 'contradiction' alone lets pass the tasks whose only upheld findings are "
                    "requirements the instruction leaves unstated (fewer sound tasks fail, see the report)")
    ap.add_argument("--max-findings", type=int, default=16, help="findings sent to confirming calls per task")
    ap.add_argument("--votes", type=int, default=3, help="literal judge: votes per task")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0, help="changes the sampling seed of every call (to repeat a run)")
    ap.add_argument("--context", type=int, default=65536, help="the served model's context length in tokens")
    ap.add_argument("--reply-tokens", type=int, default=24000, help="literal judge: max_tokens of a reply")
    ap.add_argument("--find-tokens", type=int, default=16000, help="max_tokens of a finder pass (thinking included)")
    ap.add_argument("--confirm-tokens", type=int, default=12000, help="max_tokens of a confirming call")
    ap.add_argument("--confirm-retry-tokens", type=int, default=20000, help="max_tokens of a confirming call that is "
                    "asked again because its reply was cut at the limit (never more than the context leaves room for)")
    ap.add_argument("--harvest-tokens", type=int, default=4000, help="max_tokens of the call that reads a cut pass")
    ap.add_argument("--budget", type=int, default=render.DEFAULT_BUDGET, help="characters of task files in a prompt")
    ap.add_argument("--concurrency", type=int, default=448, help="model calls in flight")
    ap.add_argument("--task-workers", type=int, default=128, help="tasks open at once")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds one model call may take")
    ap.add_argument("--deadline", type=int, default=0, help="seconds after which no model call is started or waited "
                    "for; tasks not finished by then get the verdict error (0: no deadline)")
    ap.add_argument("--no-thinking", action="store_true")
    a = ap.parse_args()
    root = Path(a.tasks)
    names = ([ln.strip() for ln in Path(a.ids).read_text().splitlines() if ln.strip()] if a.ids else
             sorted(p.name for p in root.iterdir() if (p / "instruction.md").is_file()))
    judge = Judge(a)
    t0 = time.time()
    tasks = judge.run([root / n for n in names])
    judge.pool.shutdown()
    out = {"judge": {"name": a.judge, "model": a.model, "votes": a.votes, "temperature": a.temperature,
                     "lenses": a.lenses, "find_votes": a.find_votes, "confirm_votes": a.confirm_votes,
                     "confirm_need": a.confirm_need, "uphold": a.uphold, "max_findings": a.max_findings,
                     "attempts": bool(a.attempts),
                     "reply_tokens": a.reply_tokens, "find_tokens": a.find_tokens,
                     "confirm_tokens": a.confirm_tokens, "confirm_retry_tokens": a.confirm_retry_tokens,
                     "context": a.context, "concurrency": a.concurrency, "task_workers": a.task_workers,
                     "wall_seconds": round(time.time() - t0, 1)},
           "n": len(names),
           "counts": {v: sum(t["verdict"] == v for t in tasks.values()) for v in ("pass", "fail", "error")},
           "tasks": {n: tasks[n] for n in names}}
    out["counts"]["judge_error"] = out["counts"]["error"]   # the name grade.sh's 5% check reads
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"n": out["n"], "counts": out["counts"], "seconds": out["judge"]["wall_seconds"]}))


if __name__ == "__main__":
    main()
