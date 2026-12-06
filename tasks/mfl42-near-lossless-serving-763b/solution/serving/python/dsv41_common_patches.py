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
    mib = 160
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


# Hopper has enough memory on H200 for the partition of the lookup tables
# assigned to each device. Map the 95 GB source on CPU regardless of the
# destination device; each rank narrows its mmap BEFORE copying to its table.
@patch("vllm.model_executor.model_loader.default_loader")
def _mmap_table(src, rep):
    return rep(src, "engram_config and engram_config.cpu_offload\n                    ),",
               "engram_config is not None\n                    ),")


@patch("vllm.model_executor.layers.sparse_attn_indexer")
def _hopper_index(src, rep):
    # The candidate set has one producer, and all four consumers are on this
    # same dense FP8 indexer path on SM90.
    bitsets = True
    if bitsets:
        src = rep(src, "logger = init_logger(__name__)\n", """from hopper_candidates import select as _select_candidate_blocks
from hopper_candidates import apply_mask as _apply_candidate_mask

logger = init_logger(__name__)
""")
    if True:
        src = rep(src, """        row_shard = (
            None
            if candidate_blocks is not None
            else PrefillRowShard.from_metadata(prefill_metadata, num_decode_tokens)
        )""", """        row_shard = PrefillRowShard.from_metadata(prefill_metadata, num_decode_tokens)""")
        src = rep(src, """                    chunk_candidates = candidate_blocks[
                        chunk.token_start : chunk.token_end
                    ]""", """                    chunk_candidates = candidate_blocks[row_start:row_end]""")
        src = rep(src, "            row_shard.exchange_topk(topk_indices_buffer, topk_tokens)\n",
            """            row_shard.exchange_topk(topk_indices_buffer, topk_tokens)
            if candidate_write and candidate_blocks is not None:
                row_shard.exchange_topk(candidate_blocks, """ +
            ("1 + triton.cdiv(triton.cdiv(max_model_len, candidate_block_size), 32)" if bitsets else "candidate_blocks.shape[1]") + ")\n")
    threshold = 64
    if threshold <= 0:
        return src

    src = rep(src, "        if current_platform.is_xpu():\n            if padded_q_scale is not None:",
        """        # FP8 Hopper: whole single-query rows are independent, including
        # flattened verification rows. Keep the original layout everywhere
        # outside this local scoring+selection section.
        group = get_tp_group()
        shard_rows = (next_n == 1 and batch_size >= """ + str(threshold) + """
                      and group.world_size > 1 and batch_size % group.world_size == 0
                      and decode_metadata.indices is None and not needs_padded_path
                      and dcp_world_size == 1 and not use_pcp and not use_fp4_cache)
        block_table = decode_metadata.block_table
        schedule = decode_metadata.schedule_metadata
        lo, hi = 0, num_padded_tokens
        if shard_rows:
            from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
            count = batch_size // group.world_size
            lo = group.rank_in_group * count
            hi = lo + count
            padded_q_quant_cast = padded_q_quant_cast[lo:hi]
            seq_lens = seq_lens[lo:hi]
            block_table = block_table[lo:hi]
            schedule = get_paged_mqa_logits_metadata(
                seq_lens, kv_cache.shape[1], schedule.shape[0] - 1)
        if current_platform.is_xpu():
            if padded_q_scale is not None:""")
    src = rep(src, "padded_q_quant_cast, padded_q_scale, weights[:num_padded_tokens]",
                    "padded_q_quant_cast, padded_q_scale, weights[lo:hi]")
    src = rep(src, """                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,""",
              """                decode_weights,
                seq_lens,
                block_table,
                schedule,""")
    src = rep(src, "            decode_candidates = candidate_blocks[:num_rows]",
              "            decode_candidates = candidate_blocks[lo:lo + num_rows]")
    src = rep(src, "        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]",
              """        topk_indices = topk_indices_buffer[lo:hi, :topk_tokens]
        if shard_rows:
            # Choose the same top-k kernel as for the original row count.
            topk_backend = get_indexer_topk(topk_backend).resolve_backend(
                logits, topk_tokens, num_padded_tokens)""")
    return rep(src, "        if decode_metadata.global_seq_lens is not None:",
        """        if shard_rows:
            topk_indices_buffer[:num_padded_tokens, :topk_tokens].copy_(
                group.all_gather(topk_indices.contiguous(), dim=0))
            if candidate_write and candidate_blocks is not None:
                width = """ + ("1 + triton.cdiv(triton.cdiv(max_model_len, candidate_block_size), 32)"
                               if bitsets else "candidate_blocks.shape[1]") + """
                candidate_blocks[:num_padded_tokens, :width].copy_(
                    group.all_gather(candidate_blocks[lo:hi, :width].contiguous(), dim=0))

        if decode_metadata.global_seq_lens is not None:""")

@patch("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
def _mark_replay(src, rep):
    return rep(src, "        if dummy_run and dp_sync_state is not None:\n",
        """        # The target model state just built this exact replay row map.
        self._dsv_replay_rows = None
        if not dummy_run and self._speculator_name == "DSpark":
            layers = getattr(self.model_state, "decoder_replay_layers", None)
            replay = getattr(layers, "replay_batch", None)
            if replay is not None:
                self._dsv_replay_rows = replay.rows
        if dummy_run and dp_sync_state is not None:
""")


@patch("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
def _project_replay(src, rep):
    return rep(src, "    def load_draft_model(\n", """    def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
        import window_draft
        if not window_draft.store(self, num_tokens, aux_hidden_states, num_graph_tokens):
            super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)

    def _precompute_context_kv(self, start, end, dummy_run=False):
        import window_draft
        if not window_draft.precompute(self, start, end, dummy_run):
            super()._precompute_context_kv(start, end, dummy_run)

    def load_draft_model(
""")


@patch("vllm.v1.attention.backends.mla.sparse_swa")
def _prefill_plans(src, rep):
    # The plan depends only on the immutable CPU bounds of this step and
    # the arguments. The same metadata is reused across many layers.
    return rep(src, """        if self.num_prefills == 0:
            return []

        assert self.prefill_seq_lens_cpu is not None""", """        key = (compress_ratio, prefill_chunk_size, has_compressed)
        cache = self.__dict__.setdefault("_dsv41_plans", {})
        hit = cache.get(key)
        if hit is not None:
            return hit
        plan = self._dsv41_make_plan(compress_ratio, prefill_chunk_size, has_compressed)
        cache[key] = plan
        return plan

    def _dsv41_make_plan(self, compress_ratio, prefill_chunk_size, has_compressed):
        if self.num_prefills == 0:
            return []

        assert self.prefill_seq_lens_cpu is not None""")


@patch("vllm.models.deepseek_v41.nvidia.flashmla")
def _share_mla(src, rep):
    src = rep(src, "import torch\n", "import torch\nimport hopper_shared\n")
    src = rep(src, """            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            global_indices, topk_lens = compute_global_topk_indices_and_lens(
                self.topk_indices_buffer[:num_decode_tokens],
                swa_metadata.token_to_req_indices,
                attn_metadata.block_table[:num_decodes],
                block_size,
                is_valid,
            )""", """            global_indices, topk_lens = hopper_shared.decode_indices(
                self, attn_metadata, swa_metadata, num_decodes, num_decode_tokens, block_size
            )""")
    src = rep(src, """            output.zero_()
            return""", """            if not swa_only:
                hopper_shared.reserve(self)
            output.zero_()
            return""")
    src = rep(src, """            kv, combined_indices_out, combined_lens_out = workspace
            if not swa_only:""", """            kv, combined_indices_out, combined_lens_out = workspace
            kv, refill_kv, shared_state = hopper_shared.prefill_kv(
                self, kv, attn_metadata, swa_metadata, chunk_plan,
                (chunk_start, chunk_end, chunk_N, chunk_M), combined_topk)
            if not swa_only and refill_kv:""")
    a = src.index("            combined_indices, combined_lens = combine_topk_swa_indices(")
    b = src.index("            flash_mla_sparse_fwd(", a)
    calc = src[a:b]
    return rep(src, calc, """            prefill_ids, refill_indices = hopper_shared.prefill_ids(
                self, shared_state, combined_indices_out.shape[0])
            if prefill_ids is not None:
                combined_indices_out, combined_lens_out = prefill_ids
            if refill_indices:
""" + "".join("    " + line if line.strip() else line for line in calc.splitlines(True)) + """            else:
                combined_indices, combined_lens = combined_indices_out, combined_lens_out
""")


@patch("vllm.models.deepseek_v41.attention")
def _skip_unused_heads(src, rep):
    return rep(src, """            q_padded = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(""", """            # Sparse prefill on SM90 reads just the real heads. A mixed
            # batch expands only its decoder rows at the FlashMLA boundary.
            if (q.shape[0] >= 512 and pad_to == 64 and self.n_local_heads == 8
                    and not self.accepts_unnormed_unroped_query):
                pad_to = self.n_local_heads
            q_padded = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(""")


@patch("vllm.models.deepseek_v41.nvidia.flashmla")
def _decode_heads(src, rep):
    src = rep(src, """        assert output.shape == q.shape, (""", """        assert (output.shape[0] == q.shape[0] and output.shape[-1] == q.shape[-1]
                and output.shape[1] >= q.shape[1]), (""")
    src = rep(src, """        q = q.unsqueeze(1)

        # Prepare SWA cache""", """        if q.shape[1] != self.padded_heads:
            q = torch.nn.functional.pad(q, (0, 0, 0, self.padded_heads - q.shape[1]))
        q = q.unsqueeze(1)

        # Prepare SWA cache""")
    return rep(src, """        # One FlashMLASchedMeta per layer type,""", """        if (num_decode_tokens <= 24 and self.n_local_heads == 8 and not self.kv_mxfp8
                and swa_indices.shape[-1] % 32 == 0 and swa_indices.stride(0) == swa_indices.shape[-1]
                and (topk_indices is None or topk_indices.stride(0) == topk_indices.shape[-1])):
            import hopper_decode
            hopper_decode.run(q, swa_cache, kv_cache, swa_indices, topk_indices,
                              swa_lens, topk_lens, self.attn_sink, output,
                              self.n_local_heads, self.scale, tile=32,
                              group=1 if num_decode_tokens <= 8 else 2, warps=8)
            return

        # One FlashMLASchedMeta per layer type,""")


@patch("vllm.models.deepseek_v41.attention")
def _row_q(src, rep):
    src = rep(src,"import torch\n","import torch\nimport hopper_row\n")
    src = rep(src,"        self.wo_a.is_bmm = True\n","""        hopper_row.make(self, vllm_config, quant_config, prefix, is_backbone)
        self.wo_a.is_bmm = True
""")
    src = rep(src,"""        return torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),""","""        if hopper_row.live(self, num_tokens):
            num_tokens //= 8
        return torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),""")
    src = rep(src,"""        if self.q_lora_rank % 32 == 0 and self._can_fuse_query_quant:""","""        if (self.q_lora_rank % 32 == 0 and self._can_fuse_query_quant
                and not hopper_row.live(self, qr_kv.shape[0])):""")
    return rep(src,"""        def project_query_and_cache_kv() -> torch.Tensor:
            q = self._wq_b_proj""","""        def project_query_and_cache_kv() -> torch.Tensor:
            if hopper_row.live(self, positions.shape[0]):
                return hopper_row.project(self, qr, kv, positions, attn_metadata)
            q = self._wq_b_proj""")


@patch("vllm.models.deepseek_v41.nvidia.model")
def _row_weights(src, rep):
    # The mapped target input (including scale layout) is passed directly to
    # the normal full-weight loader. Never materialize a second model in RAM.
    anchor="""            if ".shared_experts." in name:
                if is_pp_missing_parameter(name, self):"""
    return rep(src,anchor,"""            fields = name.split(".")
            if len(fields) >= 4 and ".attn." in name:
                other = None
                if name.endswith(".attn.attn_sink"):
                    other = name.removesuffix("attn_sink") + "row_sink"
                elif fields[-3] == "attn" and fields[-2] in ("wq_b","wo_a","wo_b"):
                    other = ".".join(fields[:-2] + ["row_" + fields[-2], fields[-1]])
                if other is not None and other in params_dict:
                    full_param = params_dict[other]
                    getattr(full_param,"weight_loader",default_weight_loader)(full_param,loaded_weight)
                    loaded_params.add(other)
""" + anchor)


@patch("vllm.models.deepseek_v41.nvidia.flashmla")
def _row_flash(src, rep):
    src = rep(src, "import hopper_shared\n","import hopper_shared\nimport hopper_row\n")
    src = rep(src,"        return dsv41_o_proj(self, attn_out, positions)","""        if hopper_row.live(self, positions.shape[0]):
            return hopper_row.output(self, attn_out, positions)
        return dsv41_o_proj(self, attn_out, positions)""")
    src = rep(src,"""        # Split prefill and decode
        num_decode_tokens = swa_metadata.num_decode_tokens""","""        if q.shape[0] != positions.shape[0]:
            hopper_row.attention(self, q, positions, output, swa_metadata,
                                 flashmla_metadata, self_kv_cache, swa_kv_cache)
            return

        # Split prefill and decode
        num_decode_tokens = swa_metadata.num_decode_tokens""")
    src = rep(src,'''        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = self.compress_ratio == 0''','''        swa_metadata: "DeepseekSparseSWAMetadata",
        row_span: tuple[int, int] | None = None,
    ) -> None:
        swa_only = self.compress_ratio == 0''')
    src = rep(src, """            chunk_size = chunk_end - chunk_start
            workspace = workspace_manager.get_simultaneous(""","""            chunk_size = chunk_end - chunk_start
            if row_span is not None:
                pstart = int(query_start_loc_cpu[num_decodes+chunk_start] - prefill_token_base)
                pend = int(query_start_loc_cpu[num_decodes+chunk_end] - prefill_token_base)
                left, right = max(row_span[0],pstart), min(row_span[1],pend)
                if right <= left:
                    continue
            workspace = workspace_manager.get_simultaneous(""")
    src=rep(src,"""            flash_mla_sparse_fwd(
                q=q[query_start:query_end, : self._prefill_num_heads],""","""            heads = self._prefill_num_heads
            sink = self.attn_sink
            if row_span is not None:
                heads = self.n_heads
                sink = self.row_sink
                combined_indices = combined_indices[left-pstart:right-pstart]
                combined_lens = combined_lens[left-pstart:right-pstart]
                query_start = left-row_span[0]
                query_end = right-row_span[0]
            flash_mla_sparse_fwd(
                q=q[query_start:query_end, :heads],""")
    src=rep(src,"""                attn_sink=self.attn_sink[: self._prefill_num_heads],""","""                attn_sink=sink[:heads],""")
    return rep(src,"""                out=output[query_start:query_end, : self._prefill_num_heads],""","""                out=output[query_start:query_end, :heads],""")


@patch("vllm.models.deepseek_v41.attention")
def _local_attention_out(src, rep):
    src=rep(src,"""        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The eager attention""","""        llama_4_scaling: torch.Tensor | None = None,
        row_local: bool = False,
    ) -> torch.Tensor:
        # The eager attention""")
    return rep(src,"""        return self._o_proj(attn_out, positions)""","""        if row_local:
            return hopper_row.output(self, attn_out, positions, keep_local=True)
        return self._o_proj(attn_out, positions)""")


@patch("vllm.models.deepseek_v41.nvidia.model")
def _local_mixes(src, rep):
    src=rep(src,"logger = init_logger(__name__)","import hopper_partition\n\nlogger = init_logger(__name__)")
    src=rep(src,"""            reduce_results=not fuse_mhc_all_reduce,
        )""","""            reduce_results=not fuse_mhc_all_reduce and not hasattr(self.attn,"row_wq_b"),
        )
        self._row_needs_reduce = (hasattr(self.attn,"row_wq_b")
                                  and self.ffn.experts.moe_config.skip_final_all_reduce)""")
    src=rep(src,"""            x = self.ffn(x, input_ids, mega_gate_metadata)
        if mhc_stream is not None:""","""            x = self.ffn(x, input_ids, mega_gate_metadata)
            if self._row_needs_reduce:
                x = tensor_model_parallel_all_reduce(x)
        if mhc_stream is not None:""")
    src=rep(src,"""                self.layers[idx](
                    hidden_states,""","""                hopper_partition.step(self.layers[idx],
                    hidden_states,""")
    src=rep(src,"""        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        return hidden_states, residual, post_mix, res_mix, pre_mix""","""        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        return hopper_partition.expand(hidden_states,residual,post_mix,res_mix,pre_mix,full_num_tokens)""")
    return src


@patch("vllm.models.deepseek_v41.attention")
def _local_input_projections(src,rep):
    # Project local hidden states before communication. Downstream Hopper index
    # kernels take the hidden-states argument solely for its row count/device;
    # the real projected Q, KV, scores and weights carry all the data they read.
    src=rep(src,"""        attn_out = self._alloc_attn_out(hidden_states.shape[0], hidden_states)""","""        attn_out = self._alloc_attn_out(positions.shape[0], hidden_states)""")
    return rep(src,"""        qr_kv, kv_score, indexer_weights = self._run_parallel_input_projections(
            hidden_states
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)""","""        if row_local:
            qr, qr_scale, kv, kv_score, indexer_weights = hopper_row.inputs(self,hidden_states)
            hidden_states = kv
        else:
            qr_kv, kv_score, indexer_weights = self._run_parallel_input_projections(
                hidden_states
            )
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)""")


@patch("vllm.models.deepseek_v41.common.engram")
def _engram_row(src,rep):
    src=rep(src,'''        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """hidden_states: [T, hc_mult, dim];''','''        token_mask: torch.Tensor | None = None,
        row_slice: tuple[int,int] | None = None,
    ) -> torch.Tensor:
        """hidden_states: [T, hc_mult, dim];''')
    return rep(src,'''        if self.use_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = (num_kv_tokens + tp_size - 1) // tp_size''','''        if row_slice is not None:
            start,stop=row_slice
            kv=kv[start:stop]
            num_kv_tokens=stop-start
            if token_mask is not None:
                token_mask=token_mask[start:stop]
        elif self.use_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = (num_kv_tokens + tp_size - 1) // tp_size''')

