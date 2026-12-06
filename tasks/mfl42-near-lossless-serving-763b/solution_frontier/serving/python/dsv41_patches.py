"""Source rewrites of installed vLLM 0.33.0 modules, applied at import time by sitecustomize.py (which writes the
rewritten modules to an overlay directory and imports them from there). Each entry maps a module name to a list of
rewrite functions; every anchor a rewrite replaces must occur exactly once."""
import os


def _rep(src, old, new, mod):
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"dsv41 patch for {mod}: expected 1 match, found {n}: {old[:80]!r}")
    return src.replace(old, new, 1)


PATCHES = {}


def patch(module):
    def deco(fn):
        PATCHES.setdefault(module, []).append(fn)
        return fn
    return deco


def apply(module, src):
    for fn in PATCHES.get(module, []):
        src = fn(src, lambda s, old, new: _rep(s, old, new, module))
    return src


# 1. min_p and logit_bias with speculative decoding. The V2 runner's target sampler applies both to every verified
#    position before the acceptance test (sample/min_p.py, sample/logit_bias.py via Sampler.apply_sampling_params),
#    so the stock check, a leftover of the V1 sampler, is lifted.
@patch("vllm.sampling_params")
def _spec_params(src, rep):
    return rep(src,
        "        # Some sampling parameters are not yet compatible with spec decoding.\n"
        "        if self.min_p > _SAMPLING_EPS or self.logit_bias:\n",
        "        # Some sampling parameters are not yet compatible with spec decoding.\n"
        "        if False and (self.min_p > _SAMPLING_EPS or self.logit_bias):\n")


# 2. The DSpark drafter's weights are the mtp.* tensors, which sit in their own checkpoint files. Without this hook the
#    drafter's loader reads the whole 286 GB backbone a second time to find them; with it, only the files holding
#    mtp.* tensors are opened (the embedding and LM head are aliased from the target, as before).
@patch("vllm.models.deepseek_v41.nvidia.dspark")
def _dspark_loader(src, rep):
    return rep(src,
        "    # --- Weight loading ----------------------------------------------------\n",
        "    @staticmethod\n"
        "    def is_unused_checkpoint_weight(name: str) -> bool:\n"
        "        return not name.startswith(\"mtp.\")\n\n"
        "    # --- Weight loading ----------------------------------------------------\n")


# 3. Prefill all-reduces are tokens x 5120 x 2 B: 80 MiB for an 8,192-token step, 160 MiB for the 16,384-token steps
#    this service runs, above the 64 MiB ceiling of the NVLink-multicast (torch symmetric memory) all-reduce on SM90
#    at TP8, so stock vLLM sends them to the NCCL ring kernel. Raise the ceiling to 160 MiB so they take the multicast
#    path too (bf16 in, bf16 out; it costs one 160 MiB symmetric buffer per GPU).
@patch("vllm.distributed.device_communicators.all_reduce_utils")
def _symm_mem_size(src, rep):
    mib = int(os.environ.get("DSV41_SYMM_MEM_MIB", "160"))
    return rep(src,
        'SYMM_MEM_ALL_REDUCE_MAX_SIZES = {\n    "9.0": {\n        2: 64 * MiB,  # 64 MB\n        4: 32 * MiB,  # 32 MB\n'
        '        6: 64 * MiB,  # 64 MB\n        8: 64 * MiB,  # 64 MB\n',
        'SYMM_MEM_ALL_REDUCE_MAX_SIZES = {\n    "9.0": {\n        2: 64 * MiB,  # 64 MB\n        4: 32 * MiB,  # 32 MB\n'
        f'        6: 64 * MiB,  # 64 MB\n        8: {mib} * MiB,\n')


# 4. Pin each GPU worker (all its threads) to the CPUs of its GPU's NUMA node once its device is known, before the
#    model and the pinned Engram host tables are allocated (first touch then lands on the local node).
@patch("vllm.v1.worker.gpu_worker")
def _numa_affinity(src, rep):
    return rep(src,
        "    def init_device(self):\n",
        "    def init_device(self):\n"
        "        try:\n"
        "            import dsv41_affinity\n"
        "            dsv41_affinity.pin(self.local_rank)\n"
        "        except Exception as _e:  # never fatal\n"
        "            logger.info('dsv41 affinity not applied: %s', _e)\n"
        "        return self._dsv41_init_device()\n\n"
        "    def _dsv41_init_device(self):\n")


# 5. Lenient acceptance: accept a sampled draft token x when c * p(x) >= u * q(x) (c >= 1) instead of
#    p(x) >= u * q(x) (optionally only for tokens with p(x) >= tau * max_y p(y); tau = 0, the default, gates nothing).
#    c = 1 is the standard, exact rule; the service runs c = 1.5 (serve.sh). p is the target distribution after
#    the request's own sampling parameters (temperature, top-k/top-p/min-p, penalties, logit bias), so a token they
#    exclude is never accepted, and no token's probability can grow by more than the factor c. Greedy requests are
#    unaffected. Values: DSV41_LENIENT (c) and DSV41_LENIENT_GATE (tau), read once at start-up.
@patch("vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils")
def _lenient(src, rep):
    src = rep(src,
        "    fly_entropy_ptr,\n    fly_entropy_threshold,\n    vocab_num_blocks,\n",
        "    fly_entropy_ptr,\n    fly_entropy_threshold,\n    lenient_log,\n    gate_log,\n    vocab_num_blocks,\n")
    src = rep(src,
        "                    accepted = target_logprob > tl.log(u) + draft_logprob\n",
        "                    if lenient_log > 0.0:\n"
        "                        _blk = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)\n"
        "                        _lmax = tl.load(\n"
        "                            target_local_max_ptr + logit_idx * target_local_max_stride + _blk,\n"
        "                            mask=_blk < vocab_num_blocks,\n"
        "                            other=float(\"-inf\"),\n"
        "                        )\n"
        "                        _log_pmax = tl.max(_lmax, axis=0) - step_target_lse\n"
        "                        _bonus = tl.where(target_logprob >= _log_pmax + gate_log, lenient_log, 0.0)\n"
        "                    else:\n"
        "                        _bonus = 0.0\n"
        "                    accepted = target_logprob + _bonus > tl.log(u) + draft_logprob\n")
    src = rep(src,
        "        fly_entropy,\n        fly_entropy_threshold,\n        vocab_num_blocks,\n",
        "        fly_entropy,\n        fly_entropy_threshold,\n        *_dsv41_lenient_params(),\n        vocab_num_blocks,\n")
    src += '''

import math as _dsv41_math
import os as _dsv41_os
import dsv41_dev as _dsv41_dev
# Read once per process (dsv41_dev): every tensor-parallel rank must make the same acceptance decisions.
_DSV41_GATE = float(_dsv41_os.environ.get("DSV41_LENIENT_GATE", "0.0"))


def _dsv41_lenient_params():
    c, tau = _dsv41_dev.lenient(), _DSV41_GATE
    lenient_log = _dsv41_math.log(max(1.0, c))
    gate_log = _dsv41_math.log(tau) if tau > 0.0 else -1.0e30
    return lenient_log, gate_log
'''
    return src


# 6. Scheduler: a custom scheduler (dsv41_sched.DSV41Scheduler) may hold back part of the step's token budget from
#    the running loop for short waiting prompts; the reserve is given back before the waiting loop runs, so it is only
#    ever spent on admissions, which keep every native admission and KV-cache check. Without the attribute (the stock
#    scheduler) nothing changes.
@patch("vllm.v1.core.sched.scheduler")
def _sched_reserve(src, rep):
    src = rep(src,
        "        # Encoder-related.\n        scheduled_encoder_inputs: dict[str, list[int]] = {}\n",
        "        admission_reserve = min(\n"
        "            token_budget, max(0, getattr(self, \"reserved_admission_tokens\", 0))\n"
        "        )\n"
        "        token_budget -= admission_reserve\n\n"
        "        # Encoder-related.\n        scheduled_encoder_inputs: dict[str, list[int]] = {}\n")
    src = rep(src,
        "        # Next, schedule the WAITING requests.\n",
        "        token_budget += admission_reserve\n"
        "        # Next, schedule the WAITING requests.\n")
    return src


# 7. Exact-ID logprobs (`logprob_token_ids`, and beam allowlists that use them) with speculative decoding. The V2
#    sampler computes them (sample/logprob.py, compute_topk_scores), but the verification path did not pass the
#    request's token-ID state through, so such a request failed. Forward it through the rejection sampler's chunks,
#    and let the model runner return the token-ID logprobs of verified steps (adapted from the exact recipe 3).
@patch("vllm.v1.worker.gpu.spec_decode.rejection_sampler")
def _rej_logprob_ids(src, rep):
    src = rep(src,
        """        max_num_logprobs: int,
    ) -> LogprobsTensors | None:
        if max_num_logprobs == NO_LOGPROBS:
            return None
""",
        """        max_num_logprobs: int,
        expanded_idx_mapping: torch.Tensor,
        max_per_req_token_ids: int,
    ) -> LogprobsTensors | None:
        if max_num_logprobs == NO_LOGPROBS and max_per_req_token_ids == 0:
            return None
        if max_num_logprobs == NO_LOGPROBS:
            max_num_logprobs = 0
""")
    src = rep(src,
        """            flat_sampled,
            cu_num_generated_tokens,
            logits_mode=self.sampler.logprobs_mode
""",
        """            flat_sampled,
            cu_num_generated_tokens,
            logprob_token_ids_state=self.sampler.logprob_token_ids_state,
            expanded_idx_mapping=expanded_idx_mapping,
            max_per_req_token_ids=max_per_req_token_ids,
            logits_mode=self.sampler.logprobs_mode
""")
    src = rep(src,
        """        num_reqs = input_batch.num_reqs

        if logits.shape[0] <= max_chunk_logits:
""",
        """        num_reqs = input_batch.num_reqs
        max_per_req_token_ids = (
            self.sampler.logprob_token_ids_state.max_num_token_ids(
                input_batch.idx_mapping_np
            )
        )

        if logits.shape[0] <= max_chunk_logits:
""")
    return rep(src,
        """                chunk_cu_num_logits_np,
                max_num_logprobs,
            )
""",
        """                chunk_cu_num_logits_np,
                max_num_logprobs,
                input_batch.expanded_idx_mapping[lo:hi],
                max_per_req_token_ids,
            )
""")


@patch("vllm.v1.worker.gpu.model_runner")
def _runner_logprob_ids(src, rep):
    return rep(src,
        """                    # Rejection sampler does not return logprob token ids.
                    include_token_ids=(
                        global_input_batch.num_draft_tokens == 0
                        or self.rejection_sampler is None
                    ),
""",
        """                    # The rejection sampler returns requested token-ID logprobs too.
                    include_token_ids=True,
""")


@patch("vllm.sampling_params")
def _beam_allowlist(src, rep):
    return rep(src,
        '''        if config.speculative_config is not None:
            # Rejection sampling does not yet fully support exact-ID logprobs.
''',
        '''        if config.speculative_config is not None and not (
            config.use_v2_model_runner
            and config.speculative_config.method == "dspark"
            and config.speculative_config.rejection_sample_method == "standard"
        ):
            # Rejection sampling does not yet fully support exact-ID logprobs.
''')


# 8. Draft sharpening: the drafter's logits are multiplied by s >= 1 (DSV41_DRAFT_SHARPEN, default 1, via dsv41_dev)
#    before it samples each draft token. The same multiplied logits are what gumbel_sample caches for the acceptance
#    test, so q in the test is exactly the distribution the draft token was drawn from, and the test's guarantee
#    (the verified token is distributed as p, or within the lenient factor of p) holds for any s.
@patch("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
def _draft_sharpen(src, rep):
    src = rep(src,
        "            logits_i = base_logits[:, i] + bias\n",
        "            logits_i = _dsv41_dev.sharpen(base_logits[:, i] + bias)\n")
    return src + "\nimport dsv41_dev as _dsv41_dev\n"


@patch("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
def _draft_step_hook(src, rep):
    src = rep(src,
        "        num_reqs = input_batch.num_reqs\n"
        "        if dummy_run and dp_sync_state is not None:\n"
        "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
        "        num_target_tokens = input_batch.num_tokens\n",
        "        _dsv41_dev.step_hook()\n"
        "        num_reqs = input_batch.num_reqs\n"
        "        if dummy_run and dp_sync_state is not None:\n"
        "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
        "        num_target_tokens = input_batch.num_tokens\n")
    return src + "\nimport dsv41_dev as _dsv41_dev\n"
