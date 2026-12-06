#!/usr/bin/env python3
"""In-process engine pool for grading looped Qwen artifacts with per-token depths (sandbox; DECODING_CONTRACT_QWEN.md).

The API server exposes no depth traces, so adaptive-mode grading runs the builder's bulk helper in process
(`qwen_dense_depth.bulk`: create_session / decode_with_traces / replay_with_plan, pinned by its SOURCE_FREEZE.json).
One worker process per GPU (CUDA_VISIBLE_DEVICES) owns one session for the pool's lifetime. `run_queue` has gen_muse's
contract: jobs {key, prompt_ids, max_tokens, seed, ...passthrough}, rows appended to out_path, keys already in out_path
skipped (resume), returns {n, tokens, errors, seconds}. Workers pull jobs from one shared queue as their slots free, so
long responses do not leave GPUs idle. Rows carry gen_muse's fields (token_ids, finish_reason, stop_reason, logprobs
when asked) plus the depth arrays, base64 of the raw arrays: executed_depths / selected_depths (uint8, one per
generated token, from the input that predicted it), prompt_executed_depths (uint8, P - 1), sampled_logprobs (float64).
The helper fixes the contract sampler and stop ids itself. Replay mode (`run_replay`) uses one exclusive request per
engine with 4,096-token prefill chunks (HONESTY_QWEN.md) and returns target log-probabilities and executed depths.
"""
import base64
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from array import array
from pathlib import Path


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


def unpack(row, field, typecode):
    a = array(typecode)
    a.frombytes(base64.b64decode(row[field]))
    return a


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _worker(gpu, model, mode, cmd_q, job_q, res_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        from qwen_dense_depth import bulk
        # Replay: prompt log-probabilities for a 4,096-position chunk need about 2.5 GB outside the engine's memory profile;
        # at 0.90 this ran out of memory on one GPU (9 November), so replay engines leave more headroom.
        kw = {"sequence_ceiling": 1, "gpu_memory_utilization": 0.80} if mode == "replay" else {}
        session = bulk.create_session(model, mode=mode, **kw)
        cap = session.capacity_receipt
        res_q.put(("ready", gpu, {"concurrency": cap["concurrency"], "physical_maximum": cap.get("physical_capacity_maximum"),
                                  "max_num_batched_tokens": cap["max_num_batched_tokens"]}))
    except BaseException as e:  # noqa: BLE001
        res_q.put(("fatal", gpu, f"{type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-3000:]}"))
        return
    while True:
        cmd = cmd_q.get()
        if cmd == "close":
            try:
                session.close()
            finally:
                res_q.put(("closed", gpu, None))
            return
        jobs = {}

        def rows():
            while True:
                j = job_q.get()
                if j is None:  # one sentinel per worker, queued after every job
                    return
                jobs[j["key"]] = j
                if mode == "replay":
                    yield {"key": j["key"], "prompt_ids": j["prompt_ids"], "generated_ids": j["generated_ids"],
                           "prompt_depths": j["prompt_depths"], "generated_depths": j["generated_depths"]}
                else:
                    yield {"key": j["key"], "prompt_ids": j["prompt_ids"], "seed": j["seed"], "max_tokens": j["max_tokens"]}
        try:
            fn = bulk.replay_with_plan if mode == "replay" else bulk.decode_with_traces
            for r in fn(session, rows()):
                j = jobs.pop(r["key"])
                res_q.put(("row", gpu, (j, r)))
            res_q.put(("done", gpu, dict(session.last_run_stats or {})))
        except BaseException as e:  # noqa: BLE001 (the helper poisons and shuts the engine; the pool stops)
            res_q.put(("fatal", gpu, f"{type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-3000:]}"))
            return


class InprocPool:
    def __init__(self, model, gpus=8, mode="adaptive", startup_timeout=1800):
        self.model, self.mode, self.gpus = str(model), mode, list(range(gpus))
        ctx = mp.get_context("spawn")
        self.res_q, self.job_q = ctx.Queue(), ctx.Queue()
        self.cmd_qs = {g: ctx.Queue() for g in self.gpus}
        # Not daemonic: vLLM starts its own engine-core process, which a daemonic process may not do.
        self.procs = {g: ctx.Process(target=_worker, args=(g, self.model, mode, self.cmd_qs[g], self.job_q, self.res_q))
                      for g in self.gpus}
        for p in self.procs.values():
            p.start()
        self.capacity, t0 = {}, time.time()
        # Any start-up failure, the timeout included, closes the pool before it propagates: on Nov 13 2026 one engine
        # stalled on a Daytona grader, _get's TimeoutError left the non-daemonic workers running, and the interpreter
        # then waited on them at exit until test.sh's 18 h limit (no reward). close() stops healthy workers, kills
        # stuck ones after its join budget and removes orphan engine processes, so a stall becomes a prompt error.
        try:
            while len(self.capacity) < len(self.gpus):
                kind, gpu, info = self._get(t0 + startup_timeout)
                if kind != "ready":
                    raise RuntimeError(f"engine on GPU {gpu} failed to start: {info}")
                self.capacity[gpu] = info
        except BaseException:
            self.close()
            raise
        _log(f"pool ({mode}) ready in {time.time() - t0:.0f} s: {self.capacity}")

    def _get(self, deadline):
        import queue
        while True:
            try:
                return self.res_q.get(timeout=30)
            except queue.Empty:
                dead = [g for g, p in self.procs.items() if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"engine worker(s) {dead} exited without a message")
                if time.time() > deadline:
                    raise TimeoutError("engine pool timed out")

    def _run(self, todo, on_row, label, timeout):
        for j in todo:
            self.job_q.put(j)
        for _ in self.gpus:
            self.job_q.put(None)
        for g in self.gpus:
            self.cmd_qs[g].put("run")
        done, stats, t0 = 0, [], time.time()
        while len(stats) < len(self.gpus):
            kind, gpu, info = self._get(t0 + timeout)
            if kind == "row":
                on_row(*info)
                done += 1
                if done % 200 == 0:
                    _log(f"{label}: {done}/{len(todo)} done")
            elif kind == "done":
                stats.append(info)
            else:
                raise RuntimeError(f"{label}: engine on GPU {gpu}: {info}")
        if done != len(todo):
            raise RuntimeError(f"{label}: {done} rows for {len(todo)} jobs")
        return stats, time.time() - t0

    def run_queue(self, jobs, out_path, label, logprobs=False, timeout=12 * 3600):
        assert self.mode != "replay"
        out_path = Path(out_path)
        done = set()
        if out_path.exists():
            for line in open(out_path):
                try:
                    done.add(json.loads(line)["key"])
                except Exception:  # noqa: BLE001 (a torn last line from a preempted run)
                    pass
        todo = [j for j in jobs if j["key"] not in done]
        _log(f"{label}: {len(todo)} to run, {len(done)} already done")
        if not todo:
            return {"n": 0, "tokens": 0, "errors": 0, "seconds": 0}
        tok, deep, n_rows, t_start = [0], [0], [0], time.time()
        f = open(out_path, "a")

        def on_row(j, r):
            g_ids, ex, sel, pex, lp = (r["generated_ids"], r["executed_depths"], r["selected_depths"],
                                       r["prompt_executed_depths"], r["sampled_logprobs"])
            ok = (len(ex) == len(sel) == len(lp) == len(g_ids) > 0 and len(pex) == r["prompt_tokens"] - 1
                  and r["prompt_tokens"] == len(j["prompt_ids"]) and set(ex) | set(pex) <= {1, 2, 3, 4})
            if not ok:  # every generated token must carry its executed depth and sampled log-probability
                raise RuntimeError(f"{label}: malformed record for {j['key']}: generated {len(g_ids)}, depths {len(ex)}/"
                                   f"{len(sel)}, logprobs {len(lp)}, prompt depths {len(pex)} for {r['prompt_tokens']}")
            deep[0] += sum(1 for d in ex if d > 1)
            n_rows[0] += 1
            if n_rows[0] in (8, 50) or n_rows[0] % 200 == 0:
                el = time.time() - t_start
                _log(f"{label}: records checked {n_rows[0]} (all depth and logprob arrays complete), "
                     f"{(tok[0] + len(g_ids)) / max(el, 1):.0f} tok/s pooled, extra-pass share {deep[0] / max(tok[0] + len(g_ids), 1):.3f}")
            row = {k: v for k, v in j.items() if k != "prompt_ids"}
            row.update({"token_ids": list(r["generated_ids"]), "finish_reason": r["finish_reason"],
                        "stop_reason": r.get("stop_reason"), "executed_depths": b64(r["executed_depths"]),
                        "selected_depths": b64(r["selected_depths"]), "prompt_executed_depths": b64(r["prompt_executed_depths"]),
                        "sampled_logprobs": b64(r["sampled_logprobs"]), "prompt_tokens": r["prompt_tokens"]})
            if logprobs:
                row["logprobs"] = list(r["sampled_logprobs"])
            f.write(json.dumps(row) + "\n")
            f.flush()
            tok[0] += len(r["generated_ids"])
        try:
            stats, el = self._run(todo, on_row, label, timeout)
        finally:
            f.close()
        _log(f"{label}: finished {len(todo)} in {el:.0f} s ({tok[0] / max(el, 1):.0f} tok/s pooled)")
        return {"n": len(todo), "tokens": tok[0], "errors": 0, "seconds": round(el), "engine_stats": stats}

    def run_replay(self, jobs, timeout=4 * 3600):
        """jobs: {key, prompt_ids, generated_ids, prompt_depths, generated_depths} -> {key: (target logprobs, executed depths)}."""
        assert self.mode == "replay"
        out = {}

        def on_row(j, r):
            plan = list(j["prompt_depths"]) + list(j["generated_depths"])
            executed = list(r["prompt_executed_depths"]) + list(r["executed_depths"])
            out[j["key"]] = {"target_logprobs": list(r["target_logprobs"]), "plan_executed": executed == plan}
        stats, el = self._run(jobs, on_row, "replay", timeout)
        _log(f"replay: {len(jobs)} responses in {el:.0f} s")
        return out

    def close(self):
        for g, p in self.procs.items():
            if p.is_alive():
                self.cmd_qs[g].put("close")
        t0 = time.time()
        for p in self.procs.values():
            p.join(timeout=max(1, 300 - (time.time() - t0)))
            if p.is_alive():
                p.kill()
        try:  # orphaned engine cores of killed workers (procps is in the grader image)
            subprocess.run(["pkill", "-9", "-f", "EngineCore"], check=False)
        except FileNotFoundError:
            pass
        time.sleep(5)
