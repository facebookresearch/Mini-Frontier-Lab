from dsv41_common_patches import PATCHES, apply, patch

@patch("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
def _owner_sample(src,rep):
    src=rep(src,"""            self.use_acceptance_estimator = False
        return model""","""            self.use_acceptance_estimator = False
        import hopper_owned
        hopper_owned.init(self, model, target_model)
        return model""")
    return rep(src,"""        if self._draft_topk is not None:
""","""        import hopper_owned
        if hopper_owned.sample(self, num_reqs, head_hidden):
            return
        if self._draft_topk is not None:
""")


@patch("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
def _owner_shape(src,rep):
    return rep(src,"""        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,""","""        import hopper_owned
        graph_rows = hopper_owned.plan(self,input_batch,num_reqs,dummy_run)
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            graph_rows,
            num_batch_tokens + (graph_rows-num_reqs)*self.num_query_per_req,""")


@patch("vllm.v1.worker.gpu.model_runner")
def _local_lm_projection(src, rep):
    return rep(src,"""            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_logits(local_logits, shard_metadata)
            logits = logits[:, : self.vocab_size]""","""            import hopper_owned
            if (hopper_owned.HEAD is not None and sorted_logits_indices.numel() >= 384
                    and max(shard_metadata.num_logits_per_rank) * 8 <= 2 * sorted_logits_indices.numel()):
                # v4.1 target hidden states have already passed its final norm.
                logits = torch.nn.functional.linear(
                    hidden_states[input_batch.logits_indices], hopper_owned.HEAD)
            else:
                sample_hidden_states = hidden_states[sorted_logits_indices]
                local_logits = self.model.compute_logits_local(sample_hidden_states)
                logits = all_to_all_logits(local_logits, shard_metadata)
                logits = logits[:, : self.vocab_size]""")


@patch("vllm.models.deepseek_v41.common.engram")
def _row_embedding_head(src,rep):
    src=rep(src,'''        self.q_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),''','''        import hopper_row
        if hopper_row.THRESHOLD > 0 and self.embed_tokens.tp_size == 8 and self.embed_tokens.dp_size == 1:
            self.row_wkv = ColumnParallelLinear(
                n_hash_cols * layout.head_dim, self.dim * (self.hc_mult + 1),
                bias=False, quant_config=quant_config, return_bias=False, disable_tp=True,
                prefix=f"{prefix}.wkv")
        self.q_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),''')
    return rep(src,'''        if self._batch is not None:
            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))''','''        if (row_slice is not None and self._batch is None and hasattr(self,"row_wkv")
                and hash_ids.shape[0] >= 256 and hash_ids.shape[0] % 8 == 0):
            from vllm.distributed import get_tp_group
            n=hash_ids.shape[0]
            local=self._ready_rows(n)
            # Each sender holds all tokens and 1/8 of the hash heads. Each
            # receiver needs all heads for its contiguous 1/8 of the tokens.
            received=torch.empty_like(local)
            torch.distributed.all_to_all_single(received,local.contiguous(),group=get_tp_group().device_group)
            full=received.view(8,n//8,*local.shape[1:]).transpose(0,1).reshape(n//8,-1)
            kv=self.row_wkv(full[:, :self.embed_tokens.n_hash_cols*self.embed_tokens.dim])
            start,stop=row_slice
            if token_mask is not None:
                token_mask=token_mask[start:stop]
            hash_ids=hash_ids[start:stop]
            row_slice=None
        elif self._batch is not None:
            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))''')


@patch("vllm.models.deepseek_v41.nvidia.model")
def _engram_head_weight(src,rep):
    anchor='''            fields = name.split(".")
            if len(fields) >= 4 and ".attn." in name:'''
    return rep(src,anchor,'''            if ".engram.wkv." in name:
                other=name.replace(".engram.wkv.",".engram.row_wkv.")
                if other in params_dict:
                    param=params_dict[other]
                    getattr(param,"weight_loader",default_weight_loader)(param,loaded_weight)
                    loaded_params.add(other)
'''+anchor)


@patch("vllm.v1.worker.gpu.model_runner")
def _pad_eager(src,rep):
    # Eager target batches can use the same padding sentinel path as breakable
    # graphs. In particular, no extra positions are added to a request.
    anchor='''        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0'''
    return rep(src,anchor,'''        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        if (batch_desc.cg_mode == CUDAGraphMode.NONE and num_tokens_after_padding >= 128
                and self.vllm_config.parallel_config.data_parallel_size == 1):
            padded = (num_tokens_after_padding + 7) // 8 * 8
            if padded <= self.input_buffers.positions.shape[0]:
                num_tokens_after_padding = padded
        assert num_tokens > 0''')


@patch("vllm.models.deepseek_v41.nvidia.model")
def _flow_moe(src,rep):
    anchor='''        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)'''
    src=rep(src,anchor,'''        import hopper_flow
        hopper_flow.initialize(self,vllm_config,prefix)
'''+anchor)
    anchor='''            if ".shared_experts." in name:
                if is_pp_missing_parameter(name, self):'''
    return rep(src,anchor,'''            if ".ffn.shared_experts." in name:
                import hopper_flow
                hopper_flow.weight(params_dict,loaded_params,name,loaded_weight)
'''+anchor)


@patch("vllm.v1.attention.backends.mla.indexer")
def _upper_indexer_span(src,rep):
    # The V2 async runner keeps a host UPPER bound including scheduled but as
    # yet unverified positions. The device tensors continue to mask actual keys.
    return rep(src,'''        return attn_metadata

    def update_draft_decode_metadata''','''        cpu_bounds = common_attn_metadata.seq_lens_cpu_upper_bound
        if num_decodes and cpu_bounds is not None:
            bound = int(cpu_bounds[:num_decodes].max().item())
            attn_metadata._dsv_decode_bound = max(1, (bound+self.compress_ratio-1)//self.compress_ratio)
        return attn_metadata

    def update_draft_decode_metadata''')


@patch("vllm.model_executor.layers.sparse_attn_indexer")
def _shard_ragged(src,rep):
    # All ranks use identical collective extents, even for uneven row counts.
    # Per-rank scoring, global sequence bounds, and the stock top-k backend
    # are independent of the extra gather padding, which is discarded.
    src=rep(src,"and group.world_size > 1 and batch_size % group.world_size == 0","and group.world_size > 1")
    src=rep(src,"count = batch_size // group.world_size","count = triton.cdiv(batch_size, group.world_size)")
    src=rep(src,"hi = lo + count","hi = min(lo + count, batch_size)")
    src=rep(src,"""        if shard_rows:
            topk_indices_buffer[:num_padded_tokens, :topk_tokens].copy_(
                group.all_gather(topk_indices.contiguous(), dim=0))""","""        if shard_rows:
            def gather_rows(local):
                if local.shape[0] < count:
                    local = torch.nn.functional.pad(local,(0,0,0,count-local.shape[0]),value=-1)
                return group.all_gather(local.contiguous(), dim=0)[:num_padded_tokens]
            topk_indices_buffer[:num_padded_tokens, :topk_tokens].copy_(gather_rows(topk_indices))""")
    src=rep(src,"group.all_gather(candidate_blocks[lo:hi, :width].contiguous(), dim=0)",
                "gather_rows(candidate_blocks[lo:hi, :width])")
    src=rep(src,"""            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),""","""            logit_width = max_model_len
            if (forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
                    and not torch.cuda.is_current_stream_capturing()):
                bound = getattr(attn_metadata_narrowed, "_dsv_decode_bound", max_model_len)
                logit_width = min(max_model_len, max(1024, 1 << (bound-1).bit_length()))
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),""")
    return rep(src,"""                schedule,
                max_model_len=max_model_len,""","""                schedule,
                max_model_len=logit_width,""")


@patch("vllm.model_executor.kernels.linear.mxfp8.humming")
def _wide_dense(src,rep):
    # For actual W8A16 Hopper GEMMs, cuBLAS can consume exactly dequantized
    # original BF16 values. Leave prequantized input and narrow decode kernels
    # alone. This work is restricted to small dense tensors, never routed experts.
    src=rep(src,"""        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)""","""        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16
        w = layer.weight.detach()
        n,k = w.shape
        # E8M0 scale *bytes*, not numerical conversions of their exponents.
        raw = layer.weight_scale.detach()[:n,:k//32].contiguous().view(torch.uint8)
        # Hardware microbenchmarks: a replicated 40M-element projection only
        # amortizes the BF16 bandwidth at about 160 local rows. For the small
        # shared and TP projections the crossover is lower.
        if max(n,k) >= 24576 or (k,n) == (8192,5120):
            min_rows = 160
        elif (k,n) in ((1280,4096),(1024,5120),(5120,576),(288,5120)):
            min_rows = 1
        elif (k,n) == (5120,1792):
            min_rows = 48
        else:
            min_rows = 192
        layer._dsv_min_rows = min_rows
        full = dequant_mxfp8_to_bf16(w.contiguous(), raw)
        layer.register_buffer("_dsv_bf16",full,persistent=False)
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)""")
    return rep(src,"""        return apply_humming_linear(
            layer,""","""        if (isinstance(x,torch.Tensor) and x.dtype == torch.bfloat16
                and x.numel() // x.shape[-1] >= layer._dsv_min_rows
                and not self.layer_config.input_quant_mode.should_quantize):
            return torch.nn.functional.linear(x, layer._dsv_bf16, bias)
        return apply_humming_linear(
            layer,""")


@patch("vllm.models.deepseek_v41.nvidia.ops.mhc")
def _overlap_coefficients(src,rep):
    # Both the TF32 prenorm and the split TileLang epilogue run on SM90.
    # The next coefficients can overlap the projection consuming the current
    # input. Keep the stock capture guard and join before the next boundary.
    src=rep(src,"MHC_OVERLAP_MAX_TOKENS = 16","MHC_OVERLAP_MAX_TOKENS = 64")
    return rep(src,'current_platform.is_device_capability_family(100)\n        and is_deep_gemm_supported()',
          '(current_platform.is_device_capability_family(100) or current_platform.is_device_capability_family(90))\n        and is_deep_gemm_supported()')


@patch("vllm.models.deepseek_v41.nvidia.flashmla")
def _rank_chunk_plan(src,rep):
    return rep(src,'''        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"''','''        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"
        if row_span is not None:
            chunk_plan = hopper_shared.rank_plan(swa_metadata, chunk_plan, row_span, self.compress_ratio)''')


@patch("vllm.model_executor.layers.fused_moe.experts.fused_humming_moe")
def _indexed_tiles(src,rep):
    anchor='''        self.compute_config_str = json.dumps(self.compute_config)'''
    return rep(src,anchor,'''        # The grid still comes from Humming's own SM90 kernels. Choose
        # measured tiles for these two MXFP4 x FP8 products at intermediate
        # routed row counts. Other expert shapes retain their shipped grid.
        c = self.humming_configs["w13"]
        if (type(self).__name__ == "HummingIndexedExperts" and c.shape_k == 5120
                and c.shape_n == 4608 and self.num_experts == 48 and len(self.w13_tuning_config)>38
                and len(self.w2_tuning_config)>48):
            def ranges(opts, changes):
                cuts = sorted({v for a,b,_ in opts for v in (a,b)} |
                              {v for a,b,_ in changes for v in (a,b)})
                res = []
                for lo, hi in zip(cuts, cuts[1:]):
                    cfg = next(c for a,b,c in opts if a < hi <= b)
                    for a,b,idx in changes:
                        if a < hi <= b:cfg=opts[idx][2]
                    if res and res[-1][2] == cfg:
                        res[-1]=(res[-1][0],hi,cfg)
                    else:res.append((lo,hi,cfg))
                return res
            self.w13_tuning_config = ranges(self.w13_tuning_config,[
                (248,328,2),(512,632,6),(2064,2512,12),(4136,5040,21)])
            self.w2_tuning_config = ranges(self.w2_tuning_config,[
                (4136,5040,13),(8280,10128,48)])
'''+anchor)


@patch("vllm.v1.worker.gpu.spec_decode.adaptive_verification")
def _host_draft_budget(src,rep):
    a='''        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None'''
    end=src.index('\n\ndef maybe_create_adaptive_verification_manager',src.index(a))
    return rep(src,src[src.index(a):end],'''        from hopper_budget import allocate
        return allocate(self, req_ids, idx_mapping)
''')

@patch("vllm.v1.worker.gpu.spec_decode.adaptive_verification")
def _single_verification_rank(src,rep):
    a=src.index("        assert self.cost_tables is not None\n        req_ids = list(num_tokens_per_req)")
    b=src.index("    def compact_batch(",a)
    src=rep(src,src[a:b],"""        from hopper_onepass import budget
        return budget(self,num_tokens_per_req,draft_tokens)

""")
    return rep(src,'from hopper_budget import allocate','from hopper_onepass import allocate')

@patch("vllm.models.deepseek_v41.attention")
def _history_workspace(src,rep):
    # At the original 1M model length one dense-history gather has the same
    # upper bound as four at 256K. The native planner still packs smaller
    # requests as long as their combined scratch fits.
    return rep(src,'PREFILL_CHUNK_SIZE: ClassVar[int] = 4','PREFILL_CHUNK_SIZE: ClassVar[int] = 1')


@patch("vllm.v1.attention.backends.mla.indexer")
def _wide_index_metadata(src,rep):
    src=rep(src,'return max_model_len * (576 * 2 // 132) * factor',
        'return max(max_model_len,min(max_model_len,262144) * (576 * 2 // 132) * factor)')
    return rep(src,'        if num_decodes and cpu_bounds is not None:', '''        attn_metadata._dsv_compress_ratio = self.compress_ratio
        if cpu_bounds is not None and cpu_bounds.numel():
            logical = int(cpu_bounds.max().item())
            attn_metadata._dsv_all_bound = max(1,(logical+self.compress_ratio-1)//self.compress_ratio)
        if num_decodes and cpu_bounds is not None:''')


@patch("vllm.v1.worker.gpu.model_runner")
def _wide_dispatch(src,rep):
    # Full graphs have 256K index-width storage. Beyond that, reuse the very
    # same paged kernels in eager mode with a safe CPU upper bound on the
    # current batch. Scheduler capacity, output limits and the wide page
    # tables use the model's original context limit.
    return rep(src,'        skip_compiled = False\n        if self.is_encoder_decoder', '''        skip_compiled = False
        if batch_req_state is not None:
            _rows=batch_req_state.idx_mapping_np
            _end=self.req_states.num_computed_tokens_np[_rows]+batch_req_state.num_scheduled_tokens
            skip_compiled=bool(_end.max(initial=0)>262144)
        if self.is_encoder_decoder''')


@patch("vllm.models.deepseek_v41.nvidia.model")
def _wide_bitmap_buffer(src,rep):
    return rep(src,'''                candidate_topk_blocks,
                dtype=torch.int32,''','''                max(candidate_topk_blocks, 1+(vllm_config.model_config.max_model_len+255)//256),
                dtype=torch.int32,''')


@patch("vllm.model_executor.layers.sparse_attn_indexer")
def _wide_bitmaps(src,rep):
    src=rep(src,'                            chunk_candidates.shape[1],','                            2048,')
    src=rep(src,'                    decode_candidates.shape[1],','                    2048,')
    src=rep(src,'            logit_width = max_model_len','''            logit_width = min(max_model_len,262144//getattr(attn_metadata_narrowed,"_dsv_compress_ratio",1))''')
    src=rep(src,'row_shard.exchange_topk(candidate_blocks, 1 + triton.cdiv(triton.cdiv(max_model_len, candidate_block_size), 32))','''row_shard.exchange_topk(candidate_blocks, 1 + triton.cdiv(triton.cdiv(
                    min(max_model_len,getattr(attn_metadata_narrowed,"_dsv_all_bound",max_model_len)),
                    candidate_block_size),32))''')
    return rep(src,'                width = 1 + triton.cdiv(triton.cdiv(max_model_len, candidate_block_size), 32)',
        '                width = 1 + triton.cdiv(triton.cdiv(logit_width, candidate_block_size), 32)')

@patch("vllm.models.deepseek_v41.nvidia.model_state")
def _wide_replay(src,rep):
    return rep(src,'        if cudagraphs is not None:\n','        if cudagraphs is not None and (capture_desc is not None or seq_lens.max(initial=0)<=262144):\n')


@patch("vllm.models.deepseek_v41.nvidia.ops.mhc")
def _combine_residual_input(src,rep):
    a=src.index("        if layer_input is None:\n            assert isinstance(x, torch.Tensor)")
    b=src.index("        pre_outputs = mhc_pre_delayed_overlap(",a)
    return rep(src,src[a:b],"""        if (layer_input is None and isinstance(x,torch.Tensor) and pre_mix is not None
                and norm_weight is not None and residual.shape[1:]==(4,5120)
                and x.shape[0]<=128 and x.is_contiguous() and residual.is_contiguous()
                and post_layer_mix.is_contiguous() and comb_res_mix.is_contiguous()
                and pre_mix.is_contiguous() and norm_weight.is_contiguous()):
            from hopper_mix import update
            residual,layer_input,aux=update(x,residual,post_layer_mix,comb_res_mix,pre_mix,norm_weight,norm_eps,capture_aux)
        else:
            if layer_input is None:
                assert isinstance(x,torch.Tensor)
                residual=mhc_post_tilelang(x,residual,post_layer_mix,comb_res_mix)
            aux=residual.mean(dim=1) if capture_aux else residual.new_empty(0,residual.shape[-1])
""")

@patch("starlette.requests")
def _large_json_body(src,rep):
    # msgspec preserves arbitrary-size integers, including the request seed.
    # CPython handles encodings/extensions outside msgspec's UTF-8 JSON grammar.
    return rep(src,'            self._json = json.loads(body)','''            if len(body) >= 8192:
                import msgspec
                try:
                    self._json=msgspec.json.decode(body)
                except (msgspec.DecodeError,UnicodeError,RecursionError,ValueError):
                    self._json=json.loads(body)
            else:
                self._json=json.loads(body)''')

@patch("vllm.v1.core.kv_cache_utils")
def _text_prefix_chain(src,rep):
    old='''    def request_block_hasher(request: Request) -> list[BlockHash]:
        start_token_idx ='''
    src=rep(src,old,'''    from vllm.utils.hashing import sha256 as native_sha256
    from hopper_hash import fast_chain
    chain=fast_chain() if caching_hash_fn is native_sha256 else None

'''+old)
    a='''        while True:
            end_token_idx = start_token_idx + hash_block_size'''
    return rep(src,a,'''        used_bulk=False
        while True:
            if (not used_bulk and chain is not None and prev_block_hash_value is not None and start_token_idx>0
                    and not mm_features and request.lora_request is None and request.prompt_embeds is None
                    and num_tokens-start_token_idx >= 4*hash_block_size):
                used_bulk=True
                end=(num_tokens//hash_block_size)*hash_block_size
                tail=chain(request._all_token_ids,prev_block_hash_value,start_token_idx,end,
                           hash_block_size,num_hash_lookahead_tokens)
                if tail is not None:
                    new_block_hashes.extend(tail)
                    break
            end_token_idx = start_token_idx + hash_block_size''')

