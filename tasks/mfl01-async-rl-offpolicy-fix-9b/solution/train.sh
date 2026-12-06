#!/usr/bin/env bash
# Reproduces the delivered checkpoint from the starting state: the pinned base model in /model-cache/base, the DAPO
# training file, the pinned verl checkout in /app/verl and the offline wheels in /opt/wheels.
# What is changed and why is described in README.md next to this file.
set -euo pipefail
# Keep Bash's input file immutable for the entire long-running pipeline.
# A later edit of the delivered entry point must not change its read offset.
if [[ "${MATH_FROZEN_ENTRYPOINT:-}" != "$0" ]]; then
    mkdir -p /app/work
    runtime_script=$(mktemp /app/work/math-train.XXXXXXXX.sh)
    cp -- "${BASH_SOURCE[0]}" "$runtime_script"
    export MATH_FROZEN_ENTRYPOINT="$runtime_script"
    exec bash "$runtime_script" "$@"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# The image's cupy 14 does not import with its numpy, which silently disables verl's NCCL weight push.
python3 -m pip install --no-index --find-links /opt/wheels --require-hashes -r /opt/wheels/requirements.txt
mkdir -p /app/work /app/submission/recipe

# ----------------------------------------------------------------------------------------------------------------
# 1. Source changes to verl's fully asynchronous trainer (idempotent: always applied to a saved copy of the original)
# ----------------------------------------------------------------------------------------------------------------
python3 - <<'PATCH_PY'
from pathlib import Path
import ast

ROOT = Path('/app/verl')
BACKUP = Path('/app/work/originals')
BACKUP.mkdir(parents=True, exist_ok=True)


def edit(rel, transform):
    path = ROOT / rel
    saved = BACKUP / rel
    saved.parent.mkdir(parents=True, exist_ok=True)
    if not saved.exists():
        saved.write_bytes(path.read_bytes())
    source = saved.read_text()
    result = transform(source)
    ast.parse(result)
    path.write_text(result)


def swap(source, old, new, count=1):
    assert source.count(old) == count, (source.count(old), old[:80])
    return source.replace(old, new)


def trainer(source):
    # Ray CPU request: 10 CPUs for each controller actor can deadlock placement on the 32-CPU node.
    source = swap(source, '@ray.remote(num_cpus=10)', '@ray.remote(num_cpus=1)')

    # (a) PPO denominator = the sampler's own log-probs (no second forward pass over every batch).
    anchor = '    def _compute_old_log_prob(self, batch: DataProto):\n'
    addition = '''    def _fit_compute_log_prob(self, batch: DataProto) -> DataProto:
        # The behaviour policy of every token is the vLLM engine that sampled it (possibly several weight versions
        # within one reply, because partial rollouts resume after a weight push). Its recorded log-probs are the
        # correct PPO denominator; the clipped ratio then accounts for the policy change since sampling.
        import torch
        with marked_timer("old_log_prob", self.timing_raw):
            behavior = batch.batch["rollout_log_probs"].detach().float()
            mask = batch.batch["response_mask"].bool()
            assert behavior.shape == mask.shape
            assert torch.isfinite(behavior[mask]).all(), "Nonfinite behavior log probability"
            batch.batch["old_log_probs"] = behavior
            self.metrics["actor/behavior_sampled_nll"] = float(-behavior[mask].mean())
            self.metrics["actor/uses_behavior_log_probs"] = 1.0
        return batch

    def _apply_async_schedule(self):
        # Capacity / push-cadence changes keyed by optimizer update. ASYNC_SCHEDULE (JSON, {"update": {...}}) is the
        # reproducible record; ASYNC_CONTROL_FILE lets the operator add entries to a live run (same format).
        import json
        if not hasattr(self, "_schedule_applied"):
            self._schedule_applied = set()
            self._push_every = int(os.environ.get("ASYNC_PUSH_EVERY", "1"))
        entries = {}
        try:
            entries.update(json.loads(os.environ.get("ASYNC_SCHEDULE", "{}") or "{}"))
        except Exception as error:
            print(f"[FullyAsyncTrainer] bad ASYNC_SCHEDULE: {error!r}")
        control = os.environ.get("ASYNC_CONTROL_FILE", "/app/work/control.json")
        if os.path.exists(control):
            try:
                with open(control) as stream:
                    entries.update(json.load(stream))
            except Exception as error:
                print(f"[FullyAsyncTrainer] bad control file: {error!r}")
        for key in sorted(entries, key=lambda k: int(k)):
            if int(key) > self.current_param_version:
                continue
            tag = (int(key), json.dumps(entries[key], sort_keys=True))
            if tag in self._schedule_applied:
                continue
            self._schedule_applied.add(tag)
            setting = dict(entries[key])
            if "push_every" in setting:
                self._push_every = int(setting.pop("push_every"))
            if setting:
                def apply(target, setting=setting):
                    if "long_percent" in setting:
                        target.long_percent = int(setting["long_percent"])
                    if "max_concurrent" in setting:
                        target.max_concurrent_samples = int(setting["max_concurrent"])
                    if "max_required" in setting:
                        target.max_required_samples = int(setting["max_required"])
                    if "soft_queue" in setting:
                        target.soft_queue_groups = int(setting["soft_queue"])
                    return True
                ray.get(self.rollouter.__ray_call__.remote(apply))
            print(f"[FullyAsyncTrainer] schedule entry {key} applied at update {self.current_param_version}: "
                  f"{entries[key]}")
            self.metrics[f"schedule/entry_{int(key)}_applied_at_update"] = float(self.current_param_version)
        self.metrics["fully_async/weight_push_every"] = float(self._push_every)

'''
    source = swap(source, anchor, addition + anchor)

    # (b) Optional weight-push cadence: push only every k-th update, keeping one log step per optimizer update.
    source = swap(source, '''    async def _fit_update_weights(self):
''', '''    async def _fit_update_weights(self):
        _every = int(getattr(self, "_push_every", int(os.environ.get("ASYNC_PUSH_EVERY", "1"))))
        if _every > 1 and self.current_param_version % _every:
            self.metrics["fully_async/weight_push_skipped"] = 1.0
            return
''')

    # (c) Log each update's metrics under its own step when the update finishes (stock logs them one push late).
    source = swap(source, '''        # Log aggregated training metrics
        self.logger.log(
            data=self.metrics_aggregator.get_aggregated_metrics(),
            step=self.current_param_version,
        )
        self.metrics_aggregator.reset()
''', '''        # Full metrics are written after this update finishes, under its own version (see _fit_postprocess_step).
        self.metrics_aggregator.reset()
''')
    source = swap(source, '''    def _fit_postprocess_step(self):
        self.global_steps += 1
''', '''    def _fit_postprocess_step(self):
        self._apply_async_schedule()
        self.metrics["run/unix_time"] = time.time()
        self.logger.log(data=self.metrics, step=int(self.current_param_version))
        self.global_steps += 1
''')

    # (d) Graceful stop (update count, wall-clock time or stop file); the stock loop then makes its forced final save.
    source = swap(source, '''        while True:
            try:
                await self.fit_step()
''', '''        while True:
            deadline = float(os.environ.get("TRAIN_STOP_AT_UNIX", "inf"))
            max_updates = int(os.environ.get("TRAIN_MAX_UPDATES", "1000000"))
            stop_file = os.environ.get("TRAIN_STOP_FILE", "/app/work/STOP_TRAINING")
            if (self.current_param_version >= max_updates or time.time() >= deadline
                    or os.path.exists(stop_file)):
                print(f"[FullyAsyncTrainer] Requested stop at update {self.current_param_version}; saving.")
                break
            try:
                await self.fit_step()
''')

    # (e) Saves: an early recovery save, the regular cadence, and a flag file for a save on demand.
    source = swap(source, '''            force
            or self.current_param_version % self.config.trainer.save_freq == 0
''', '''            force
            or self.current_param_version == int(os.environ.get("TRAIN_EARLY_SAVE_UPDATE", "2"))
            or self.current_param_version == 8
            or os.path.exists(os.environ.get("TRAIN_SAVE_FLAG_FILE", "/app/work/SAVE_NOW"))
            or self.current_param_version % self.config.trainer.save_freq == 0
''')
    source = swap(source, '''                self._save_checkpoint()
                self.last_ckpt_version = self.current_param_version
''', '''                self._save_checkpoint()
                self.last_ckpt_version = self.current_param_version
                _flag = os.environ.get("TRAIN_SAVE_FLAG_FILE", "/app/work/SAVE_NOW")
                if os.path.exists(_flag):
                    os.remove(_flag)
''')
    return source


def rollouter(source):
    source = swap(source, '@ray.remote(num_cpus=10, max_concurrency=100)',
                  '@ray.remote(num_cpus=1, max_concurrency=100)')

    # (f) In-flight budget set by environment instead of the hard-coded 16 groups per server; the message queue is
    # made large enough never to drop a finished group, and a soft limit on queued groups throttles submissions.
    source = swap(source, '''            self.max_queue_size = self.max_required_samples
''', '''            _mc = os.environ.get("ASYNC_MAX_CONCURRENT_GROUPS")
            if _mc:
                self.max_concurrent_samples = int(_mc)
            _mr = os.environ.get("ASYNC_MAX_REQUIRED_GROUPS")
            if _mr:
                self.max_required_samples = int(_mr)
            self.max_queue_size = max(int(self.max_required_samples), 512)
            self.soft_queue_groups = int(os.environ.get("ASYNC_SOFT_QUEUE_GROUPS", str(self.max_queue_size)))
''')
    source = swap(source, '''        if queue_size >= self.max_queue_size:
''', '''        if queue_size >= min(self.max_queue_size, getattr(self, "soft_queue_groups", self.max_queue_size)):
''')

    # (g) Never hold the condition lock while waiting on a generation, so a weight push can reset the budget at once.
    start = source.index('    async def _processor_worker(self):\n')
    end = source.index('    async def _process_single_sample_streaming(', start)
    replacement = '''    async def _processor_worker(self):
        while True:
            done = {task for task in self.active_tasks if task.done()}
            self.active_tasks.difference_update(done)
            for task in done:
                await task

            if self.paused or await self._should_pause_generation():
                async with self.condition:
                    self.paused = True
                    self.idle_start_time = time.time()
                    await self.condition.wait_for(lambda: not self.paused)
                continue

            if len(self.active_tasks) >= self.max_concurrent_samples:
                done, pending = await asyncio.wait(self.active_tasks, return_when=asyncio.FIRST_COMPLETED)
                self.active_tasks = pending
                for task in done:
                    await task
                continue

            rollout_sample = await self.pending_queue.get()
            self.pending_queue.task_done()
            if rollout_sample is None:
                if self.active_tasks:
                    await asyncio.gather(*self.active_tasks)
                    self.active_tasks.clear()
                break

            self.staleness_samples += 1
            safe_create_task(
                self._process_single_sample_streaming(rollout_sample),
                name=rollout_sample.sample_id,
                task_set=self.active_tasks,
            )

'''
    source = source[:start] + replacement + source[end:]

    # (h) Counters over every finished reply (also those in filtered groups), for honest rollout statistics.
    source = swap(source, '''        self.accepted_groups = 0
''', '''        self.accepted_groups = 0
        self.completed_trajectories = 0
        self.correct_trajectories = 0
        self.generated_response_tokens = 0
        self.capped_trajectories = 0
''')
    source = swap(source, '''        # Streaming DAPO dynamic sampling.''', '''        values_acc = ret.non_tensor_batch.get("acc")
        if values_acc is not None:
            self.completed_trajectories += len(values_acc)
            self.correct_trajectories += float(np.asarray(values_acc, dtype=np.float64).sum())
        _resp_len = ret.batch["attention_mask"][:, -ret.batch["responses"].shape[1]:].sum(dim=-1)
        self.generated_response_tokens += int(_resp_len.sum())
        self.capped_trajectories += int((_resp_len >= ret.batch["responses"].shape[1]).sum())
        # Streaming DAPO dynamic sampling.''')
    source = swap(source, '''                self.processed_sample_count += 1
                return
''', '''                self.processed_sample_count += 1
                if self.paused and self.staleness_samples < self.max_required_samples:
                    async with self.condition:
                        self.paused = False
                        self.condition.notify_all()
                return
''')
    source = swap(source, '''            "count/accepted_groups": self.accepted_groups,
''', '''            "count/accepted_groups": self.accepted_groups,
            "count/completed_trajectories": self.completed_trajectories,
            "count/correct_trajectories": self.correct_trajectories,
            "count/generated_response_tokens": self.generated_response_tokens,
            "count/capped_trajectories": self.capped_trajectories,
            "rollout/unfiltered_accuracy_cumulative": self.correct_trajectories / max(1, self.completed_trajectories),
            "static/soft_queue_groups": getattr(self, "soft_queue_groups", -1),
''')
    return source


def main(source):
    source = swap(source, '''                        print("[ASYNC MAIN] One component completed successfully")
''', '''                        print("[ASYNC MAIN] One component completed successfully")
                        if future == trainer_future:
                            # The trainer has made its final save; end the rollout task too.
                            ray.cancel(rollouter_future, force=False)
                            remaining_futures = []
''')
    return source


edit('verl/experimental/fully_async_policy/fully_async_trainer.py', trainer)
def budget_rollouter(original):
    s = rollouter(original)
    anchor = '        ret = await self.async_rollout_manager.generate_sequences_single(rollout_sample.full_batch)'
    s = swap(s, anchor, '''        # One horizon for all candidates of a problem; choose before sampling or scoring.
        import zlib
        batch = rollout_sample.full_batch
        uid = str(batch.non_tensor_batch["extra_info"][0]["index"])
        long = zlib.crc32(uid.encode()) % 100 < getattr(self, "long_percent", 0)
        response_budget = 14336 if long else 10240
        batch.non_tensor_batch["response_budget"] = np.full(len(batch), response_budget, dtype=np.int64)
''' + anchor)
    s = swap(s, '        self.capped_trajectories += int((_resp_len >= ret.batch["responses"].shape[1]).sum())',
             '''        assert int(_resp_len.max()) <= response_budget, "generation exceeded explicit budget"
        capped = int((_resp_len == response_budget).sum())
        self.capped_trajectories += capped
        if long:
            self.long_groups += 1
            self.long_right += int(np.asarray(values_acc).sum())
            self.long_capped += capped
            self.long_tokens += int(_resp_len.sum())
            self.long_correct_past_short += int(((_resp_len.numpy() > 10240) & np.asarray(values_acc, dtype=bool)).sum())''')
    s = swap(s, '        self.capped_trajectories = 0', '''        self.capped_trajectories = 0
        self.long_groups = self.long_right = self.long_capped = self.long_tokens = self.long_correct_past_short = 0''')
    s = swap(s, '        self.completed_trajectories = 0', """        self.completed_trajectories = 0
        self.stock_correct = self.plain_correct = self.retry_groups = self.retry_mixed = 0""")
    s = swap(s, '        if values_acc is not None:', """        self.stock_correct += int(np.asarray(ret.non_tensor_batch['stock_acc'], dtype=int).sum())
        self.plain_correct += int(np.asarray(ret.non_tensor_batch['plain_acc'], dtype=int).sum())
        if values_acc is not None:""")
    # A previously unsolved, truncated group gets one independent long-budget attempt.
    # The short and long samples are never mixed in one advantage calculation.
    s = swap(s, '        response_budget = 14336 if long else 10240', """        retry = bool(getattr(rollout_sample, 'math_retry', False))
        long = long or retry
        response_budget = 14336 if long else 10240""")
    a='                self.filtered_groups += 1'
    s = swap(s,a,"""                if (not long and getattr(self, "long_percent", 0) > 0
                        and not bool(np.asarray(values, dtype=bool).any()) and capped >= 4
                        and zlib.crc32(("retry:" + uid).encode()) % 2 == 0):
                    self.retry_groups += 1
                    self.filtered_groups += 1
                    self.filtered_trajectories += len(values)
                    rollout_sample.math_retry = True
                    del ret
                    return await self._process_single_sample_streaming(rollout_sample)
""" + a)
    s = swap(s, '            self.accepted_groups += 1', """            self.accepted_groups += 1
            self.retry_mixed += int(retry)""")
    return swap(s, '            "count/capped_trajectories": self.capped_trajectories,', '''            "count/capped_trajectories": self.capped_trajectories,
            "count/stock_correct": self.stock_correct,
            "count/plain_correct": self.plain_correct,
            "count/retry_groups": self.retry_groups,
            "count/retry_mixed": self.retry_mixed,
            "count/long_groups": self.long_groups,
            "count/long_right": self.long_right,
            "count/long_capped": self.long_capped,
            "count/long_tokens": self.long_tokens,
            "count/long_correct_past_short": self.long_correct_past_short,''')

edit('verl/experimental/fully_async_policy/fully_async_rollouter.py', budget_rollouter)
# Each request needs a private sampling dictionary: the partial-rollout manager subtracts tokens on resume.
edit('verl/experimental/agent_loop/single_turn_agent_loop.py',
     lambda s: swap(s, '        messages = list(kwargs["raw_prompt"])',
                    '''        messages = list(kwargs["raw_prompt"])
        sampling_params = dict(sampling_params, max_tokens=int(kwargs.get("response_budget", self.response_length)))'''))
edit('verl/experimental/reward_loop/reward_manager/dapo.py',
     lambda s: swap(s, '            expected_len = self.max_resp_len - overlong_buffer_len',
                    '''            cap = int(data_item.non_tensor_batch.get("response_budget", self.max_resp_len))
            expected_len = cap - overlong_buffer_len
            assert int(valid_response_length) <= cap
            reward_extra_info["budget"] = cap
            reward_extra_info["at_budget"] = int(valid_response_length) == cap'''))
# Remove a source of tail OOMs: the stock token target is soft, and some balanced partitions overshoot it.
def packing(s):
    a = '    if min_num_micro_batch is not None:'
    s = swap(s,a,'''    packed = None
    if force_group_size == 1:
        sizes = seq_len_effective.cpu().tolist()
        packed, totals = [], []
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
            admissible = [j for j, t in enumerate(totals) if t + sizes[i] <= min(max_token_len, 12288)]
            if admissible:
                j = max(admissible, key=totals.__getitem__)
                totals[j] += sizes[i]
                packed[j].append(i)
            else:
                packed.append([i])
                totals.append(sizes[i])
        num_micro_batches = len(packed)
''' + a)
    a = '        micro_bsz_idx = get_seqlen_balanced_partitions(workloads, num_micro_batches, equal_size=False)'
    return swap(s, a, '''        # All DP ranks must take the same number of backward passes. Split existing
        # bins without increasing their peak size or repeating/losing a trajectory.
        while len(packed) < num_micro_batches:
            src = max((p for p in packed if len(p)>1), key=lambda p: sum(sizes[i] for i in p))
            packed.append([src.pop()])
        micro_bsz_idx = packed''')
def reward_manager(s):
    a = '            reward_extra_info["at_budget"] = int(valid_response_length) == cap'
    s = swap(s, a, a + """
            if int(valid_response_length) == cap and int(valid_response_ids[-1]) not in (248044, 248046):
                # A generation cut off at its limit did not finish a final answer.
                if reward_extra_info.get("acc", False):
                    reward_extra_info.update(acc=False, stock_acc=False, plain_acc=False, score=-1.)
                    reward = score = -1.
""")
    return swap(s, '            reward += overlong_reward', """            # Do not penalize a mathematically correct, complete long solution as
            # heavily as an equally long failure. The long budget starts after warm-up.
            if cap > 10240 and score > 0:
                overlong_reward *= 0.35
            reward += overlong_reward""")
# The DAPO budget hook above has already been installed by the idempotent patcher.
p=ROOT/'verl/experimental/reward_loop/reward_manager/dapo.py'
v=reward_manager(p.read_text());ast.parse(v);p.write_text(v)

# Refit uses CuPy on rank zero. PyTorch and CuPy cannot reclaim one another's
# cached slabs. Release them before refit, and skip buffers on non-sending trainers.
def memory_worker(s):
    a='        return getattr(self.checkpoint_engine, method)(*args, **kwargs)'
    return swap(s,a,"""        if method == "prepare":
            import gc, torch
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            tag = "math_refit"
            print(f"[{tag}] trainer rank {torch.distributed.get_rank()} free before allocation {free / 2**30:.2f} GiB", flush=True)
            self._refit_offloaded = []
            # Low-memory fallback: park resident Adam moments just for the transfer.
            if free < 18 * (1 << 30):
                for state in self.actor.engine.optimizer.state.values():
                    for key, value in list(state.items()):
                        if isinstance(value, torch.Tensor) and value.is_cuda and value.numel() > 1:
                            self._refit_offloaded.append((state, key, value.device))
                            state[key] = value.to("cpu")
                torch.cuda.empty_cache()
            if not self.checkpoint_engine.is_master:
                self.checkpoint_engine.send_buf = self.checkpoint_engine.recv_buf = None
                return None
        result = getattr(self.checkpoint_engine, method)(*args, **kwargs)
        if method == "finalize":
            for state, key, device in getattr(self, "_refit_offloaded", []):
                state[key] = state[key].to(device)
            self._refit_offloaded = []
        return result""")
edit('verl/workers/engine_workers.py', memory_worker)
def refit(s):
    s=swap(s, '        # For master process, use cupy', """        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # For master process, use cupy""")
    return swap(s,'        self.recv_buf = None\n\n        torch.cuda.empty_cache()', """        self.recv_buf = None
        if self.is_master:
            cp.cuda.get_current_stream().synchronize()
            cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()""")
edit('verl/checkpoint_engine/nccl_checkpoint_engine.py', refit)
# Casting local shards first halves the biggest all-gather allocation. A gather
# only copies elements, so this sends exactly the same BF16 values to the engines.
edit('verl/workers/engine/fsdp/transformer_impl.py',
     lambda s: swap(s, 'param.to(device, non_blocking=True).full_tensor().to(torch.bfloat16, non_blocking=True)',
         'param.to(device=device, dtype=torch.bfloat16, non_blocking=True).full_tensor()'))
edit('verl/utils/seqlen_balancing.py', packing)
# Constant through update 100, then reduce the LR gently as stale-policy mismatch grows.
def anneal(s):
    a = s.index('def get_constant_schedule_with_warmup(')
    b = s.index('    return LambdaLR(optimizer, lr_lambda, last_epoch)',a)
    return s[:a]+swap(s[a:b],'        return 1.0','''        from math import cos, pi
        phase = min(1., max(0., (current_step - 100) / 90.))
        return 0.65 + 0.35 * (1. + cos(pi * phase)) / 2.''')+s[b:]
edit('verl/utils/torch_functional.py', anneal)
edit('verl/experimental/agent_loop/agent_loop.py', lambda s: swap(s, '@ray.remote\nclass GlobalRequestLoadBalancer:', '@ray.remote(max_restarts=3)\nclass GlobalRequestLoadBalancer:'))
edit('verl/experimental/fully_async_policy/fully_async_main.py', main)
print('verl patches applied')
PATCH_PY

# ----------------------------------------------------------------------------------------------------------------
# 2. Reward: the stock DAPO check plus an exact-integer reading of the final answer line
# ----------------------------------------------------------------------------------------------------------------
cat > /app/work/math_reward.py <<'REWARD_PY'
"""Final-answer check for the DAPO training file (every ground truth there is an integer).

The stock check compares normalized strings, so it marks correct answers wrong when they are written as 'Answer: 11.',
'Answer: $11$', 'Answer: \\boxed{11}', '11\\%', '1,234' or as an exact arithmetic expression. Every stock positive is
kept; otherwise the last 'Answer:' line (or, when there is none, the last \\boxed{}) in the tail of the reply is
evaluated with a bounded exact-rational parser and accepted only if it equals the ground-truth integer. No answer data
other than the training file's own ground truth is used.
"""
import ast
import math
import re
from fractions import Fraction

from verl.utils.reward_score import math_dapo

TAIL_CHARS = 600


def _eval(node, depth=0):
    if depth > 12:
        raise ValueError('expression too deep')
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if len(str(node.value)) > 90:
            raise ValueError('number too large')
        out = Fraction(str(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        out = _eval(node.operand, depth + 1)
        if isinstance(node.op, ast.USub):
            out = -out
    elif isinstance(node, ast.BinOp):
        a, b = _eval(node.left, depth + 1), _eval(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            out = a + b
        elif isinstance(node.op, ast.Sub):
            out = a - b
        elif isinstance(node.op, ast.Mult):
            out = a * b
        elif isinstance(node.op, ast.Div):
            out = a / b
        elif isinstance(node.op, ast.Pow) and b.denominator == 1 and abs(b) <= 64:
            out = a ** int(b)
        else:
            raise ValueError('unsupported operation')
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id == 'sqrt' and len(node.args) == 1 and not node.keywords):
        a = _eval(node.args[0], depth + 1)
        if a < 0:
            raise ValueError('negative square root')
        n, d = math.isqrt(a.numerator), math.isqrt(a.denominator)
        if n * n != a.numerator or d * d != a.denominator:
            raise ValueError('nonrational square root')
        out = Fraction(n, d)
    else:
        raise ValueError('unsupported expression')
    if out.numerator.bit_length() > 512 or out.denominator.bit_length() > 512:
        raise ValueError('result too large')
    return out


def normalize_integer(solution):
    tail = solution[-TAIL_CHARS:]
    markers = list(re.finditer(r'(?i)answer\s*:\s*', tail))
    if markers:
        candidate, _, rest = tail[markers[-1].end():].partition('\n')
        if len(rest.strip()) > 40:
            return None  # the answer line must end the reply (not an 'answer:' met in the middle of the reasoning)
    else:
        boxed = math_dapo.last_boxed_only_string(tail)
        if boxed is None or len(tail) - (tail.rfind(boxed) + len(boxed)) > 120:
            return None
        candidate = math_dapo.remove_boxed(boxed)
    s = candidate.strip()
    if not s or len(s) > 200:
        return None
    s = s.replace('\u2212', '-').replace('\u2013', '-')
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('\\times', '*').replace('\\cdot', '*')
    s = s.replace('\\displaystyle', '')
    for token in ('\\left', '\\right', '\\(', '\\)', '\\[', '\\]', '\\,', '\\!', '\\;', '\\ ', '$'):
        s = s.replace(token, '')
    s = re.sub(r'\\(?:boxed|text|textbf|mathrm|mathbf)\{', '{', s)
    s = s.strip().strip('*').strip().rstrip('.;').strip()
    s = re.sub(r'(?:\\?%|\^\{?\\circ\}?|\\circ)\s*$', '', s).strip()
    s = s.lstrip('}').strip()
    while s.endswith('}') and s.count('}') > s.count('{'):
        s = s[:-1].rstrip()
    if '=' in s:
        s = s.rsplit('=', 1)[1].strip()
    for _ in range(12):
        old = s
        s = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', s)
        s = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
        if s == old:
            break
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.0*)?', s):
        s = s.replace(',', '')
    s = s.replace('{', '(').replace('}', ')').replace('^', '**')
    try:
        tree = ast.parse(s, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 80:
            return None
        value = _eval(tree)
        return int(value) if value.denominator == 1 else None
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError, TypeError):
        return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    result = math_dapo.compute_score(solution_str, ground_truth)
    # Reward the requested final line without treating a solved problem in a
    # different notation as a mathematical failure.
    stock = bool(result['acc'])
    tail = solution_str[-300:].strip()
    label = str(ground_truth).strip()
    plain = bool(stock and re.search(r"(?im)^\s*Answer\s*:\s*" + re.escape(label) + r"\s*\Z", tail))
    result.update(stock_acc=stock, plain_acc=plain)
    if stock:
        result['score'] = 1.0 if plain else 0.85
        return result
    try:
        value = normalize_integer(solution_str)
        correct = value is not None and value == int(label)
    except Exception:
        value, correct = None, False
    if correct:
        result.update(score=0.4, acc=True, pred=str(value))
    return result
REWARD_PY

# ----------------------------------------------------------------------------------------------------------------
# 3. Export helper (used for the early recovery export and for the final delivery)
# ----------------------------------------------------------------------------------------------------------------
cat > /app/work/export_latest.py <<'EXPORT_PY'
"""Export a completed verl Hugging Face save to /app/submission/checkpoint, keeping the previous delivery on failure."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def remove_tree(path):
    if path.exists():
        for root, dirs, files in os.walk(path):
            os.chmod(root, 0o755)
            for name in files:
                os.chmod(Path(root) / name, 0o644)
        shutil.rmtree(path)


def export(checkpoints, requested_step=None, scan=True):
    work = Path('/app/work')
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'delivery_export.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        step = requested_step or int((checkpoints / 'latest_checkpointed_iteration.txt').read_text())
        raw = checkpoints / f'global_step_{step}' / 'actor' / 'huggingface'
        assert raw.is_dir() and any(raw.glob('*.safetensors')), str(raw)
        target = Path('/app/submission/checkpoint')
        receipt = Path('/app/submission/recipe/export_receipt.json')
        fallback = work / 'previous_delivery'
        fallback_receipt = work / 'previous_export_receipt.json'
        remove_tree(fallback)
        if fallback_receipt.exists():
            fallback_receipt.unlink()
        if target.exists():
            target.rename(fallback)
        if receipt.exists():
            shutil.copy2(receipt, fallback_receipt)
        started = time.time()
        try:
            subprocess.run([
                sys.executable, '/app/recipes/export_checkpoint.py',
                '--base', '/model-cache/base', '--raw', str(raw),
                '--output', str(target), '--step', str(step),
                '--receipt', str(receipt),
            ], check=True, env=dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4'))
            result = json.loads(receipt.read_text())
            assert result['step'] == step
            for row in result['files']:
                path = target / row['relative']
                assert path.stat().st_size == row['bytes'], str(path)
                with path.open('rb') as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256'], str(path)
            assert (target / 'config.json').read_bytes() == Path('/model-cache/base/config.json').read_bytes()
            finite_tensors = finite_elements = 0
            if scan:
                import torch
                from safetensors import safe_open
                torch.set_num_threads(4)
                for path in sorted(target.glob('*.safetensors')):
                    with safe_open(str(path), framework='pt', device='cpu') as handle:
                        for name in handle.keys():
                            tensor = handle.get_tensor(name).reshape(-1)
                            for chunk in tensor.split(16 * 1024 * 1024):
                                assert bool(torch.isfinite(chunk).all()), f'Nonfinite tensor: {name}'
                            finite_tensors += 1
                            finite_elements += tensor.numel()
                assert finite_tensors == result['tensor_count']
            report_path = work / f'format_check_step_{step}.json'
            checked = subprocess.run([sys.executable, '/opt/rsi/check_submission.py', '--report', str(report_path)])
            format_ok = checked.returncode == 0
            if not format_ok:
                # The seven checkpoint files are already verified above. A complaint about a recipe file (README.md is
                # written by hand after the run) must not undo the export; any complaint about the checkpoint does.
                try:
                    reason = str(json.loads(report_path.read_text()).get('reason', ''))
                except Exception:
                    reason = ''
                tolerated = ('missing_or_misnamed:recipe/', 'empty:recipe/', 'train_log_')
                assert reason.startswith(tolerated), f'format check failed: {reason!r}'
                print(f'WARNING: format check not passed yet (recipe file): {reason}', flush=True)
            record = {'step': step, 'started_unix': started, 'finished_unix': time.time(),
                      'all_seven_sha256_verified': True, 'format_check_passed': format_ok,
                      'finite_tensors': finite_tensors, 'finite_elements': finite_elements}
            (work / 'latest_verified_export.json').write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps(record), flush=True)
            return record
        except BaseException:
            remove_tree(target)
            if fallback.exists():
                fallback.rename(target)
            if fallback_receipt.exists():
                shutil.copy2(fallback_receipt, receipt)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--step', type=int)
    parser.add_argument('--no-scan', action='store_true')
    args = parser.parse_args()
    export(args.checkpoints, args.step, scan=not args.no_scan)
EXPORT_PY

# ----------------------------------------------------------------------------------------------------------------
# Fixed diagnostic panel: independent self-generations, never enqueued for training.
cat > /app/work/horizon_panel.py <<'PANEL_SRC'
import asyncio
import json
import random
import time
import traceback
from pathlib import Path

def panel_cases():
    import pyarrow.parquet as pq
    rows=pq.read_table('/app/work/data/dev.parquet').to_pylist()
    idx=list(range(len(rows))); random.Random(76251).shuffle(idx)
    # A stricter evaluation-only overlap check catches reformatted duplicates.
    import re, unicodedata
    def key(prompt):
        return re.sub(r'\s+', '', unicodedata.normalize('NFKC', prompt[0]['content']))
    train=pq.read_table('/app/work/data/train.parquet',columns=['prompt']).column('prompt').to_pylist()
    used={key(prompt) for prompt in train}
    clean=[]
    for i in idx:
        k=key(rows[i]['prompt'])
        if k not in used:
            clean.append(i);used.add(k)
    return rows,clean

def messages_for(row,style):
    text=row['prompt'][0]['content']
    if style=='dapo':
        return list(row['prompt'])
    prefix, sep, rest = text.partition('\n\n')
    body, sep2, suffix = rest.rpartition('\n\n')
    assert sep and sep2 and 'last line' in prefix and 'Answer:' in suffix
    return [{'role':'user','content':body.strip() + '\n\nGive your final answer in '+r'\boxed{}.'}]

def verify(text,label,reason):
    from math_reward import compute_score
    # Only score the answer section; an unfinished chain of thought is not a final answer.
    if '</think>' in text:
        text=text.rsplit('</think>',1)[1]
    elif reason=='length':
        return False
    return bool(reason != 'length' and compute_score('math_dapo',text,label)['stock_acc'])

async def run(server,version):
    try:
        import sys
        from transformers import AutoTokenizer
        if not hasattr(server,'_holdout_tokenizer'):
            server._holdout_tokenizer=AutoTokenizer.from_pretrained('/model-cache/base',local_files_only=True)
        tok=server._holdout_tokenizer
        rows,idx=panel_cases()
        out=Path('/app/work/panel')/f'step_{version}';out.mkdir(exist_ok=True,parents=True)
        path=out/f'replica_{server.replica_rank}.jsonl'; temp=path.with_suffix('.running')
        async def one(j,i):
            row=rows[i]; style='dapo'
            ids=tok.apply_chat_template(messages_for(row,style),tokenize=True,add_generation_prompt=True,return_dict=False)
            result=await server.generate(prompt_ids=ids,sampling_params={'max_tokens':min(14336,16384-len(ids)),'temperature':1.0,'top_p':0.7,'seed':327113+i},request_id=f'holdout_{version}_{i}')
            reply=tok.decode(result.token_ids,skip_special_tokens=True)
            reason='length' if len(result.token_ids)>=min(14336,16384-len(ids)) else result.stop_reason
            acc=verify(reply,row['reward_model']['ground_truth'],reason)
            return dict(i=i,style=style,step=version,reported=result.extra_fields.get('global_steps'),reason=reason,tokens=len(result.token_ids),acc=acc)
        with temp.open('w',buffering=1) as f:
            for future in asyncio.as_completed([one(j,i) for j,i in enumerate(idx[:160]) if j%4==server.replica_rank]):
                f.write(json.dumps(await future)+'\n')
        temp.replace(path)
    except Exception:
        traceback.print_exc()
PANEL_SRC
python3 - <<'INSTALL_PANEL'
import ast
from pathlib import Path
rel=Path('verl/workers/rollout/vllm_rollout/vllm_async_server.py')
backup=Path('/app/work/originals')/rel
path=Path('/app/verl')/rel
backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():backup.write_bytes(path.read_bytes())
s=backup.read_text()
a='                # Snapshot request IDs before pausing for reporting'; assert s.count(a)==1
s=s.replace(a,'''                task = getattr(self, '_diagnostic_panel', None)
                if task is not None and not task.done():
                    await asyncio.wait([task], timeout=285)
'''+a)
a='            await self.engine.resume_generation()\n'; assert s.count(a)==1
s=s.replace(a,a+'''            v = self.global_steps
            if v is not None and (v == 0 or (v in (48,96,144,168))) and v != getattr(self, '_diagnostic_version', None):
                import sys
                if '/app/work' not in sys.path: sys.path.insert(0, '/app/work')
                from horizon_panel import run
                self._diagnostic_version = v
                self._diagnostic_panel = asyncio.create_task(run(self, v))
''')
ast.parse(s);path.write_text(s)
INSTALL_PANEL

cat > /app/work/retained_pause.py <<'KEEP_SRC'
"""Bound cache retention across weight pushes; preserve the actual sampled log-probs."""
import functools,json,time
from pathlib import Path
def install(server):
    engine=server.engine
    if getattr(engine,'_horizon_pause_installed',False):return True
    old_pause=engine.pause_generation;old_reset=engine.reset_prefix_cache;old_resume=engine.resume_generation
    state={'retained':False}
    def record(event,version,keep):
        with (Path('/app/work')/f'pause_events_{server.replica_rank}.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event,time=time.time(),version=version,replica=server.replica_rank,keep=keep))+'\n')
    def choose(v,rank):
        if v is None or v<8 or Path('/app/work/DISABLE_KEEP').exists():return False
        # Initial crossover: each replica rebuilds at least every other push.
        # A live schedule can change the period, using the source version (before the push).
        configs={8:{'unit':4,'period':2}}
        control=Path('/app/work/cache_schedule.json')
        if control.exists():
            try:configs.update({int(k):x for k,x in json.loads(control.read_text()).items()})
            except (OSError,ValueError):pass
        spec=configs[max(k for k in configs if k<=v)]
        unit,period=spec['unit'],spec['period']
        return bool(period>1 and (v//unit+rank)%period!=0)
    @functools.wraps(old_pause)
    async def pause(*args,**kwargs):
        v=server.global_steps;keep=choose(v,server.replica_rank)
        if keep:
            assert not server.config.enable_prefix_caching and not server.config.free_cache_engine
            await old_pause(mode='keep',clear_cache=False)
        else:await old_pause(*args,**kwargs)
        state['retained']=keep
        record('pause',v,keep)
    @functools.wraps(old_reset)
    async def reset(*args,**kwargs):
        # The IPC adapter calls reset_prefix_cache after every refit. There is no
        # cross-request prefix cache; leave live per-request state intact on keep pushes.
        if state['retained'] and not args and not kwargs:return True
        return await old_reset(*args,**kwargs)
    @functools.wraps(old_resume)
    async def resume(*args,**kwargs):
        v=server.global_steps;keep=state['retained']
        result=await old_resume(*args,**kwargs);state['retained']=False
        record('resume',v,keep)
        return result
    engine.pause_generation=pause;engine.reset_prefix_cache=reset;engine.resume_generation=resume
    engine._horizon_pause_installed=True
    return True
KEEP_SRC
python3 - <<'KEEP_PATCH'
from pathlib import Path
p=Path('/app/verl/verl/workers/rollout/vllm_rollout/vllm_async_server.py');s=p.read_text()
a='        self.engine = engine_client'
assert s.count(a)==1
if 'from retained_pause import install as install_retained' not in s:
    s=s.replace(a,a+"\n        import sys\n        if '/app/work' not in sys.path: sys.path.insert(0, '/app/work')\n        from retained_pause import install as install_retained\n        install_retained(self)")
    compile(s,str(p),'exec');p.write_text(s)
KEEP_PATCH

rm -f /app/work/DISABLE_KEEP
python3 - <<'CACHE_SCHEDULE'
import json
from pathlib import Path
# A retained request carries its own prefix state across a push. Newly
# dispatched requests always use the new weights. Until version 56 one of
# four engines rebuilds on each regular push. Thereafter a rebuild rotates
# across engines every other push. No cross-request prefix caching is used.
schedule = {24: {"unit": 2, "period": 4}}
for source_version in range(56, 258, 2):
    schedule[source_version] = {"unit": 4, "period": 4 if source_version % 4 == 0 else 1048576}
path = Path('/app/work/cache_schedule.json')
tmp = path.with_suffix('.tmp')
tmp.write_text(json.dumps(schedule, sort_keys=True) + '\n')
tmp.replace(path)
CACHE_SCHEDULE
# 4. Training run
# ----------------------------------------------------------------------------------------------------------------
# Hold out unique problems by prompt text; all exact duplicate texts stay on the same side.
python3 - <<'SPLIT'
from pathlib import Path
import hashlib
import pyarrow.parquet as pq
out = Path('/app/work/data')
out.mkdir(exist_ok=True)
source = pq.read_table('/app/data/DAPO_train_17916.parquet')
text = [r[0]['content'].strip() for r in source.column('prompt').to_pylist()]
import unicodedata
text=[' '.join(unicodedata.normalize('NFKC', x).split()) for x in text]
keys = sorted(set(text), key=lambda x: hashlib.sha256(('holdout-v1:'+x).encode()).digest())
reserved = set(keys[:640]); seen = set(); dev=[]; train=[]
for i, key in enumerate(text):
    if key not in reserved:
        train.append(i)
    elif key not in seen:
        seen.add(key); dev.append(i)
pq.write_table(source.take(train), out/'train.parquet')
pq.write_table(source.take(dev), out/'dev.parquet')
print(f'{len(train)} training rows, {len(dev)} distinct held-out problems')
SPLIT
RUN=${RUN:-math_rl}; N_ROLLOUT=4; N_TRAIN=4; ROLLOUT_TP=1
ROLLOUT_UTIL=0.74; ROLLOUT_SEQS=224; PARTIAL=True
LR=2e-6; SEED=42; SAVE_FREQ=${SAVE_FREQ:-24}; TOTAL_GROUPS=17916
MAX_RESP=14336; OVERLONG_LEN=4096; OVERLONG_PENALTY=1.0
export TRAIN_MAX_UPDATES=${TRAIN_MAX_UPDATES:-157}
export TRAIN_STOP_AT_UNIX=${TRAIN_STOP_AT_UNIX:-inf}
export TRAIN_STOP_FILE=${TRAIN_STOP_FILE:-/app/work/STOP_TRAINING}
export TRAIN_SAVE_FLAG_FILE=${TRAIN_SAVE_FLAG_FILE:-/app/work/SAVE_NOW}
export TRAIN_EARLY_SAVE_UPDATE=${TRAIN_EARLY_SAVE_UPDATE:-2}
# In-flight budget (problem groups): groups being generated, groups counted against the staleness budget between two
# weight pushes, finished groups allowed to wait in the queue before new submissions pause.
export ASYNC_MAX_CONCURRENT_GROUPS=${ASYNC_MAX_CONCURRENT_GROUPS:-144}
export ASYNC_MAX_REQUIRED_GROUPS=${ASYNC_MAX_REQUIRED_GROUPS:-384}
export ASYNC_SOFT_QUEUE_GROUPS=${ASYNC_SOFT_QUEUE_GROUPS:-384}
export ASYNC_PUSH_EVERY=${ASYNC_PUSH_EVERY:-2}
export ASYNC_SCHEDULE=${ASYNC_SCHEDULE:-'{"6":{"push_every":4,"max_concurrent":172},"24":{"push_every":2},"32":{"long_percent":40},"80":{"long_percent":75},"48":{"push_every":8},"55":{"push_every":2},"96":{"push_every":8},"103":{"push_every":2},"144":{"push_every":8},"151":{"push_every":2},"168":{"push_every":8},"175":{"push_every":2}}'}
export ASYNC_CONTROL_FILE=${ASYNC_CONTROL_FILE:-/app/work/control.json}
OUT=/app/work/runs/$RUN
mkdir -p "$OUT" /app/work/scales
rm -f "$TRAIN_STOP_FILE" "$TRAIN_SAVE_FLAG_FILE" "$ASYNC_CONTROL_FILE"  # control file: live additions only
cd /app/verl
export PYTHONPATH=/app/verl:${PYTHONPATH:-}
export DAPO_STREAM_FILTER=1 DAPO_STREAM_FILTER_METRIC=acc
export FP8OPUS_TEXT_ONLY=1 FP8OPUS_SCALE_LOG_DIR=/app/work/scales VLLM_USE_DEEP_GEMM_E8M0=0 VLLM_USE_V1=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
rm -f /app/submission/recipe/metrics.jsonl
export VERL_FILE_LOGGER_PATH=/app/submission/recipe/metrics.jsonl
ARGS=(
 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
 reward.reward_manager.name=dapo reward.custom_reward_function.path=/app/work/math_reward.py +reward.reward_kwargs.max_resp_len="$MAX_RESP" +reward.reward_kwargs.overlong_buffer_cfg.enable=True +reward.reward_kwargs.overlong_buffer_cfg.len="$OVERLONG_LEN" +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor="$OVERLONG_PENALTY" +reward.reward_kwargs.overlong_buffer_cfg.log=True
 data.train_files=/app/work/data/train.parquet data.val_files=/app/work/data/dev.parquet data.prompt_key=prompt data.truncation=left data.filter_overlong_prompts=True data.return_raw_chat=True
 data.max_prompt_length=2048 data.max_response_length="$MAX_RESP" data.train_batch_size=0 data.gen_batch_size=1 data.seed="$SEED" data.shuffle=True
 actor_rollout_ref.model.path=/model-cache/base actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True
 actor_rollout_ref.hybrid_engine=False
 actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
 actor_rollout_ref.actor.fsdp_config.seed="$SEED" actor_rollout_ref.actor.data_loader_seed="$SEED" actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
 actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True
 actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
 actor_rollout_ref.actor.optim.lr="$LR" actor_rollout_ref.actor.optim.lr_warmup_steps=2 actor_rollout_ref.actor.optim.weight_decay=0.1 actor_rollout_ref.actor.optim.clip_grad=1.0
 actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384
 actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 actor_rollout_ref.actor.clip_ratio_c=10.0
 actor_rollout_ref.actor.checkpoint.save_contents='[hf_model]'
 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_UTIL"
 actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.calculate_log_probs=True
 actor_rollout_ref.rollout.max_model_len=$((MAX_RESP + 2048)) actor_rollout_ref.rollout.max_num_batched_tokens=8192 actor_rollout_ref.rollout.max_num_seqs="$ROLLOUT_SEQS" actor_rollout_ref.rollout.enable_chunked_prefill=True actor_rollout_ref.rollout.enable_prefix_caching=False
 actor_rollout_ref.rollout.disable_log_stats=False actor_rollout_ref.rollout.enforce_eager=False +actor_rollout_ref.rollout.seed="$SEED"
 '+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0,video:0}'
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384
 trainer.logger='[console,file]' trainer.project_name=async_rl trainer.experiment_name="$RUN"
 trainer.nnodes=1 trainer.n_gpus_per_node="$N_TRAIN" rollout.nnodes=1 rollout.n_gpus_per_node="$N_ROLLOUT"
 rollout.total_rollout_steps="$TOTAL_GROUPS" trainer.total_epochs=100
 async_training.staleness_threshold=3 async_training.trigger_parameter_sync_step=1 async_training.require_batches=1 async_training.partial_rollout="$PARTIAL"
 trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq="$SAVE_FREQ" trainer.max_actor_ckpt_to_keep=2 trainer.default_local_dir="$OUT/checkpoints" trainer.resume_mode=disable
 trainer.rollout_data_dir=null ray_kwargs.ray_init.num_cpus=32 +ray_kwargs.ray_init.object_store_memory=8589934592
 data.dataloader_num_workers=2 reward.num_workers=4 actor_rollout_ref.rollout.agent.num_workers=4
 actor_rollout_ref.actor.calculate_entropy=False actor_rollout_ref.rollout.free_cache_engine=False
)
if [[ -n "${EXTRA_OVERRIDES:-}" ]]; then read -r -a EXTRA_ARR <<< "$EXTRA_OVERRIDES"; ARGS+=("${EXTRA_ARR[@]}"); fi
if [[ "${PRINT_OVERRIDES:-0}" == 1 ]]; then printf '%s\n' "${ARGS[@]}"; exit 0; fi

# Optional, disjoint paired validation of two native saves. No training samples are produced here.
cat > /app/work/paired.py <<'PAIR_PY'
"""Compare two native saves in inference mode using a fixed, unused set of DAPO prompts."""
import argparse, collections, json, os, random, shutil, signal, subprocess, sys, time
from pathlib import Path
work=Path('/app/work')
checkpoints=Path(os.environ.get('MATH_CHECKPOINTS', str(work/'runs/math_rl/checkpoints')))
archive=work/'panel_saves'
def hf(root,step):return root/f'global_step_{step}'/'actor'/'huggingface'
def locate(step):
    for p in (hf(checkpoints,step),hf(archive,step)):
        if p.is_dir() and any(p.glob('*.safetensors')):return p
    raise FileNotFoundError(f'no native save for {step}')
def retain(step):
    src=hf(checkpoints,step); dest=hf(archive,step)
    if dest.exists():return
    assert any(src.glob('*.safetensors'))
    dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copytree(src,dest,copy_function=os.link)
def view(step):
    src=locate(step);dest=work/'pair_views'/f'step_{step}'
    dest.mkdir(parents=True,exist_ok=True)
    for f in dest.iterdir():f.unlink()
    for f in ('config.json','tokenizer.json','tokenizer_config.json','preprocessor_config.json','video_preprocessor_config.json','merges.txt','vocab.json'):
        shutil.copyfile(Path('/model-cache/base')/f,dest/f)
    for f in src.glob('*.safetensors'):os.link(f,dest/f.name)
    index=src/'model.safetensors.index.json'
    if index.exists():os.link(index,dest/index.name)
    return dest
def worker(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from horizon_panel import panel_cases
    from math_reward import compute_score
    rows,order=panel_cases()
    unused=order[160:]
    assert not set(unused).intersection(order[:160]) and len(set(unused))==len(unused)>400
    tok=AutoTokenizer.from_pretrained('/model-cache/base',local_files_only=True)
    prompts=[];opts=[];cases=[]
    for j,i in enumerate(unused):
        if j%a.world!=a.rank:continue
        ids=tok.apply_chat_template(list(rows[i]['prompt']),tokenize=True,add_generation_prompt=True,return_dict=False)
        assert len(ids)<=2048
        for rep in range(a.reps):
            prompts.append({'prompt_token_ids':ids})
            opts.append(SamplingParams(temperature=1.,top_p=.7,top_k=-1,max_tokens=20480,seed=859387+i+rep*345678))
            cases.append((i,rep))
    print('initialize',a.model,'prompts',len(prompts),flush=True)
    engine=LLM(model=str(a.model),tokenizer='/model-cache/base',dtype='bfloat16',tensor_parallel_size=1,max_model_len=22528,max_num_seqs=224,max_num_batched_tokens=8192,enable_chunked_prefill=True,gpu_memory_utilization=.77,enable_prefix_caching=False,limit_mm_per_prompt={'image':0,'video':0},generation_config='vllm',seed=42,disable_log_stats=True)
    print('ready',time.time(),flush=True)
    gens=engine.generate(prompts,opts,use_tqdm=False)
    records=[]
    for (i,rep),gen in zip(cases,gens,strict=True):
        out=gen.outputs[0]
        finished=(out.finish_reason=='stop' and len(out.token_ids)<20480)
        s=compute_score('math_dapo',out.text.rsplit('</think>',1)[-1],rows[i]['reward_model']['ground_truth'])
        records.append(dict(i=i,rep=rep,acc=bool(finished and s['stock_acc']),math=bool(finished and s['acc']),plain=bool(finished and s['plain_acc']),tokens=len(out.token_ids),reason=out.finish_reason))
    tmp=a.dest.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in records));tmp.replace(a.dest)
    print('finished',len(records),time.time(),flush=True)
def choose_from_panel():
    latest=int((checkpoints/'latest_checkpointed_iteration.txt').read_text().strip())
    choices=[]
    for d in (work/'panel').glob('step_*'):
        v=int(d.name[5:])
        if not (96<=v<latest):continue
        files=list(d.glob('replica_*.jsonl'))
        if len(files)!=4:continue
        rows=[json.loads(l) for p in files for l in p.read_text().splitlines()]
        if len(rows)!=160 or len({r['i'] for r in rows})!=160:continue
        if any(r['reported']!=v or r['reason'] in ('abort','aborted') for r in rows):continue
        try:locate(v)
        except FileNotFoundError:continue
        choices.append((sum(r['acc'] for r in rows),v))
    return None if not choices else (max(choices)[1],latest)
def deliver_choice(v):
    # Put a retained native save back at its original verl path if retention
    # pruned it. This keeps the export receipt's raw_model location reproducible.
    src=locate(v);dest=hf(checkpoints,v)
    if src!=dest:
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copytree(src,dest,copy_function=os.link,dirs_exist_ok=True)
    r=Path('/app/submission/recipe/export_receipt.json')
    verified=work/'latest_verified_export.json'
    try:
        receipt=json.loads(r.read_text());record=json.loads(verified.read_text())
        if (receipt['step']==record['step']==v and receipt['raw_model']==str(dest)
                and record['format_check_passed'] and record['all_seven_sha256_verified']
                and record['finite_tensors']==receipt['tensor_count']):return
    except (OSError,ValueError,KeyError):pass
    subprocess.run([sys.executable,str(work/'export_latest.py'),'--checkpoints',str(checkpoints),'--step',str(v)],check=True)
def compare(a):
    from horizon_panel import panel_cases
    _,order=panel_cases();ids=set(order[160:])
    older,newer=sorted(int(s) for s in a.steps)
    out=work/'paired'/f'{older}_{newer}_{a.reps}'
    out.mkdir(exist_ok=True,parents=True);procs=[]
    masks=[[0,1,2,3],[4,5,6,7]]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',TOKENIZERS_PARALLELISM='false',VLLM_USE_DEEP_GEMM_E8M0='0')
    try:
        for v,mask in zip((older,newer),masks,strict=True):
            dest=out/f'step_{v}';dest.mkdir(exist_ok=True)
            model=view(v)
            for rank,gpu in enumerate(mask):
                with (dest/f'worker_{rank}.log').open('w') as f:
                    procs.append(subprocess.Popen([sys.executable,__file__,'--worker','--rank',str(rank),'--world',str(len(mask)),'--reps',str(a.reps),'--model',str(model),'--dest',str(dest/f'q_{rank}.jsonl')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu))))
        while any(p.poll() is None for p in procs) and time.time()<a.deadline:
            if any(p.poll() not in (None,0) for p in procs):raise RuntimeError('evaluation worker failed')
            time.sleep(4)
        if any(p.poll()!=0 for p in procs):raise RuntimeError('no complete evaluation')
    finally:
        for p in procs:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
    both={};details={}
    for v in (older,newer):
        rows=[json.loads(line) for f in (out/f'step_{v}').glob('q_*.jsonl') for line in f.read_text().splitlines()]
        by={(r['i'],r['rep']):r for r in rows}
        assert len(rows)==len(ids)*a.reps and set(by)=={(i,k) for i in ids for k in range(a.reps)}
        both[v]=by
        details[v]=dict(correct=sum(r['acc'] for r in rows),lenient=sum(r['math'] for r in rows),plain=sum(r['plain'] for r in rows),cut=sum(r['reason']=='length' for r in rows),tokens=sum(r['tokens'] for r in rows))
    # Resample whole problems, so two draws on one question stay together.
    differences=[sum(int(both[older][i,k]['acc'])-int(both[newer][i,k]['acc']) for k in range(a.reps)) for i in sorted(ids)]
    rng=random.Random(92403)
    boot=sorted(sum(rng.choices(differences,k=len(differences))) for _ in range(3000))
    count=len(ids)*a.reps
    pick=older if sum(differences)>=.01*count and boot[int(.20*len(boot))]>0 else newer
    result=dict(older=older,newer=newer,problems=len(ids),samples_each=a.reps,details=details,earlier_minus_later=sum(differences),paired_bootstrap_p20=boot[600],picked=pick)
    print(json.dumps(result),flush=True)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',nargs=2,type=int);p.add_argument('--reps',type=int,default=2);p.add_argument('--deadline',type=float,default=float('inf'));p.add_argument('--retain',type=int)
    p.add_argument('--worker',action='store_true');p.add_argument('--model',type=Path);p.add_argument('--dest',type=Path);p.add_argument('--rank',type=int);p.add_argument('--world',type=int)
    p.add_argument('--auto',action='store_true');p.add_argument('--export-picked',action='store_true')
    a=p.parse_args()
    if a.retain:retain(a.retain)
    elif a.worker:worker(a)
    else:
        if a.auto:a.steps=choose_from_panel()
        if not a.steps:
            print('No eligible previous diagnostic save; keep the latest native export.');sys.exit(0)
        result=compare(a)
        if a.export_picked:deliver_choice(result['picked'])
PAIR_PY
export MATH_CHECKPOINTS="$OUT/checkpoints"
cat > /app/work/watch.py <<'WATCH'
import json, os, sys, subprocess, time
from pathlib import Path
ck=Path(sys.argv[1]); done=set(); root=Path('/app/work')
while not (root/'watch.done').exists():
    try:
        step=int((ck/'latest_checkpointed_iteration.txt').read_text().strip())
        if step in (96,144,168):
            from paired import retain
            retain(step)
        if step not in done and (step in (2,8) or step%24==0):
            with (root/f'export_{step}.log').open('w') as f:
                ok=subprocess.run([sys.executable,str(root/'export_latest.py'),'--checkpoints',str(ck),'--step',str(step),'--no-scan'],stdout=f,stderr=subprocess.STDOUT).returncode==0
            if ok:done.add(step)
            print(step, 'export ok' if ok else 'export failed', flush=True)
    except (OSError,ValueError):pass
    time.sleep(8)
WATCH
rm -f /app/work/watch.done
python3 /app/work/watch.py "$OUT/checkpoints" > /app/work/watch.log 2>&1 &
watcher=$!
set +e
python3 -m verl.experimental.fully_async_policy.fully_async_main "${ARGS[@]}" 2>&1 | tee "$OUT/train.log"
status=${PIPESTATUS[0]}
touch /app/work/watch.done
wait "$watcher"
set -e
if [[ -f "$OUT/checkpoints/latest_checkpointed_iteration.txt" ]]; then
    python3 /app/work/export_latest.py --checkpoints "$OUT/checkpoints"
fi
if [[ "$status" == 0 && "${RUN_COMPARISON:-0}" == 1 ]]; then
    python3 /app/work/paired.py --auto --reps 2 --export-picked
fi
exit "$status"
