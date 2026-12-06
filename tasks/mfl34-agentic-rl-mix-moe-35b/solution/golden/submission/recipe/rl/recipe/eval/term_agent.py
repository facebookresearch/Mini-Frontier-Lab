"""Stand-alone driver for the Nemotron terminal tasks, close to the evaluation harness (mini-swe-agent, /app/harness):
one `bash` tool, the prompts of /app/harness/mini.yaml (the strings of /app/rl/bash_agent_loop.py), reasoning of earlier
steps passed back, a format-error / length message when a reply has no tool call, sessions on the Docker-free terminal
environment server, reward from the task's own tests.

    term_agent.py --tasks tasks.txt --out results.jsonl [--base http://127.0.0.1:9000/v1] [--steps 60] [--conc 64]
                  [--max-tokens 20480] [--ctx-budget 0] [--cmd-timeout 120] [--temperature 0.6 --top-p 0.95 --top-k 20]
                  [--deadline-min 0]

Used for (a) the terminal hold-out check of a served checkpoint and (b) the screening pass of the start checkpoint
(one episode per candidate training task, see build_data.py). Per episode it writes: reward, steps, how it ended
(submit / steps / budget / context / deadline / error), the reply sizes and the context size.
"""
import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="http://127.0.0.1:9000/v1")
ap.add_argument("--model", default="student")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--conc", type=int, default=64)
ap.add_argument("--max-tokens", type=int, default=20480)
ap.add_argument("--ctx-budget", type=int, default=0, help="end the episode when its context passes this many tokens (0 = no limit)")
ap.add_argument("--cmd-timeout", type=int, default=120)
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--top-k", type=int, default=20)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--deadline-min", type=float, default=0, help="episodes still running this many minutes after the start are "
                "stopped, verified as they are and recorded with ended=deadline (0 = no limit)")
ap.add_argument("--env-url", default=None)
ap.add_argument("--env-token", default=None)
ap.add_argument("--base-loop", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base", "bash_agent_loop.py"))
args = ap.parse_args()
src = open(args.base_loop).read()   # the prompt strings of the RL loop (= /app/harness/mini.yaml), without importing verl
ns = {}
exec(src[src.index("SUBMIT ="):src.index("def _env")], ns)
SUBMIT, SYSTEM, INSTANCE, BASH_SCHEMA = ns["SUBMIT"], ns["SYSTEM"], ns["INSTANCE"], ns["BASH_SCHEMA"]
URL = args.env_url or open("/app/rl/envserver/.url").read().strip()
TOK = args.env_token or open("/app/rl/envserver/.token").read().strip()
FORMAT_ERR = ("Tool call error:\n\n<error>\nNo tool calls found in the response. Every response MUST include at least one tool call.\n</error>\n\n"
              "Here is general guidance on how to submit correct toolcalls:\n\nEvery response needs to use the 'bash' tool at least once to execute commands.\n\n"
              "Call the bash tool with your command as the argument:\n- Tool: bash\n- Arguments: {\"command\": \"your_command_here\"}\n\n"
              "If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`\nwithout any other command.")
LEN_ERR = ("Your previous response reached the output token limit (finish_reason=length) before you produced a tool call, so it was cut off. "
           "Respond more concisely and finish with exactly one bash tool call. If you need to think more, do so briefly.")


T_END = time.time() + args.deadline_min * 60 if args.deadline_min else None


def obs(rc, out):
    if len(out) < 10000:
        return json.dumps({"returncode": rc, "output": out}, indent=2)
    return json.dumps({"returncode": rc, "output_head": out[:5000], "output_tail": out[-5000:],
                       "elided_chars": len(out) - 10000, "warning": "Output too long."}, indent=2)


async def env(s, path, payload, timeout=900):
    async with s.post(URL + path, json=payload, headers={"X-Token": TOK}, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        return await r.json()


async def run_task(s, sem, idx, task, fout):
    async with sem:
        t0 = time.time()
        rec = {"task": task}
        try:
            r = await env(s, "/reset", {"suite": "nvterm", "task": task})
        except Exception as e:  # noqa: BLE001
            r = {"error": repr(e)[:200]}
        if "error" in r:
            rec.update(error=r["error"])
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            return
        sid = r["session"]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTANCE.format(task=r["instruction"])}]
        steps, ended, fmt_err, length_err, err = 0, "steps", 0, 0, None
        reply_tokens, ctx, n_cmd, exec_sec = [], 0, 0, 0.0
        try:
            while steps < args.steps:
                if T_END and time.time() >= T_END:
                    ended = "deadline"
                    break
                steps += 1
                body = {"model": args.model, "messages": msgs, "tools": [BASH_SCHEMA], "max_tokens": args.max_tokens,
                        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                        "seed": args.seed * 1000003 + idx * 1009 + steps}
                limit = max(5.0, T_END - time.time()) if T_END else 3600
                try:
                    async with s.post(args.base + "/chat/completions", json=body, timeout=aiohttp.ClientTimeout(total=limit)) as resp:
                        j = await resp.json()
                except asyncio.TimeoutError:
                    if not T_END:
                        raise
                    steps -= 1
                    ended = "deadline"
                    break
                if "choices" not in j:
                    ended, err = "context", str(j)[:300]
                    break
                ch = j["choices"][0]
                m = ch["message"]
                reply_tokens.append(j["usage"]["completion_tokens"])
                ctx = j["usage"]["prompt_tokens"] + j["usage"]["completion_tokens"]
                am = {"role": "assistant", "content": m.get("content") or ""}
                rc = m.get("reasoning_content") or m.get("reasoning")
                if rc:
                    am["reasoning_content"] = rc
                tcs = m.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = [{"id": tc.get("id"), "type": "function", "function": tc["function"]} for tc in tcs]
                msgs.append(am)
                if not tcs:
                    if ch.get("finish_reason") == "length":
                        length_err += 1
                        msgs.append({"role": "user", "content": LEN_ERR})
                    else:
                        fmt_err += 1
                        msgs.append({"role": "user", "content": FORMAT_ERR})
                else:
                    submitted = False
                    for tc in tcs:
                        try:
                            cmd = json.loads(tc["function"]["arguments"]).get("command", "")
                        except Exception:  # noqa: BLE001
                            cmd = ""
                        if str(cmd).strip() == SUBMIT:
                            submitted, out = True, obs(0, "")
                        else:
                            t1 = time.time()
                            e = await env(s, "/exec", {"session": sid, "command": str(cmd), "timeout": args.cmd_timeout},
                                          timeout=args.cmd_timeout + 120)
                            exec_sec += time.time() - t1
                            n_cmd += 1
                            out = obs(e.get("returncode", -1), e.get("output", e.get("error", "")))
                        msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": out})
                    if submitted:
                        ended = "submit"
                        break
                if args.ctx_budget and ctx >= args.ctx_budget:
                    ended = "budget"
                    break
        except Exception as e:  # noqa: BLE001
            ended, err = "error", repr(e)[:300]
        try:
            v = await env(s, "/verify", {"session": sid})
        except Exception as e:  # noqa: BLE001
            v = {"reward": 0.0, "verify_error": repr(e)[:200]}
        try:
            await env(s, "/close", {"session": sid})
        except Exception:  # noqa: BLE001
            pass
        rec.update(reward=v.get("reward", 0.0), steps=steps, ended=ended, completion_tokens=sum(reply_tokens),
                   max_reply=max(reply_tokens or [0]), ctx=ctx, n_cmd=n_cmd, fmt_err=fmt_err, length_err=length_err,
                   err=err, exec_sec=round(exec_sec, 1), sec=round(time.time() - t0, 1), reply_tokens=reply_tokens)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()


async def main():
    tasks = [l.strip() for l in open(args.tasks) if l.strip()]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["task"] for l in open(args.out) if l.strip()}
    todo = [(i, t) for i, t in enumerate(tasks) if t not in done]
    sem = asyncio.Semaphore(args.conc)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        with open(args.out, "a") as fout:
            await asyncio.gather(*(run_task(s, sem, i, t, fout) for i, t in todo))
    rs = [json.loads(l) for l in open(args.out) if l.strip()]
    ok = [r for r in rs if "error" not in r]
    print("episodes %d  mean reward %.4f  (env errors %d)" % (len(ok), sum(r["reward"] for r in ok) / max(1, len(ok)), len(rs) - len(ok)))


asyncio.run(main())
