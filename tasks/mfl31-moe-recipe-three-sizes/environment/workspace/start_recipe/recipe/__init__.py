"""Start recipe with ordered asynchronous batch loading, plus an incremental decoder.

One raw-token producer overlaps loading with one live GPU update. Main-thread
example preparation overlaps that update; its entire result is synchronized
before state donation to the next call. Independent loss/drop metrics are read
one dispatch later. Model initialization, optimizer and schedules remain fixed.
"""

from __future__ import annotations

import gc
import math
import time

from .prefetch import BatchPrefetch
from .deadline import DeadlineHeadroom

import jax
import jax.numpy as jnp
import jmp
import numpy as np

SEQ_LEN = 4096
VOCAB = 16384

# (width, layers, heads, local_kv, global_kv, batch)
RUNGS = {
    "d512": (512, 6, 4, 1, 1, 128),
    "d768": (768, 8, 6, 1, 1, 128),
    "d1024": (1024, 12, 8, 2, 1, 256),
}
# Original fast_track data-matched schedule lengths. Runtime truncation must not silently retune
# the optimizer heuristic, warmup, beta2, or decay by replacing these with a timing-derived count.
BASELINE_STEPS = {"d512": 2385, "d768": 6930, "d1024": 9270}
# Measured runner step medians seed a conservative stopping bound.
# These timing observations do not change the optimizer schedule.
STEP_ESTIMATE_S = {"d512": 0.2541, "d768": 0.4320, "d1024": 1.4329}
MEASURED_SAVE_S = {"d512": 2.8, "d768": 8.1, "d1024": 21.8}
SAVE_RESERVE_S = {rung: 1.5 * MEASURED_SAVE_S[rung] + STEP_ESTIMATE_S[rung]
                  for rung in STEP_ESTIMATE_S}
# One queued-or-fetching raw batch, plus at most one main-thread next example.
PREFETCH_DEPTH = 1
LOADER_JOIN_MIN_S = 1.0  # operational timeout allowance, in addition to measured save reserve
FETCH_WAIT_CAP_S = 5.0  # tolerate loader jitter when the external budget has room
H100_DROPLESS_IMPLEMENTATION = "sonic"


def _model_kwargs(rung: str) -> dict:
    width, depth, heads, local_kv, global_kv, _ = RUNGS[rung]
    return dict(
        vocab_size=VOCAB, dense_mlp=False, hidden_dim=width, intermediate_dim=width // 2,
        shared_expert_intermediate_dim=width // 2, num_shared_experts=2, num_experts=384,
        num_experts_per_token=8, num_layers=depth + depth % 2, num_heads=heads,
        num_kv_heads=max(local_kv, global_kv), local_kv_heads=local_kv, global_kv_heads=global_kv,
        head_dim=128, max_seq_len=SEQ_LEN, sliding_window=2048, global_every=4, capacity_factor=1.15,
        initializer_std=0.5 / math.sqrt(width), qk_mult=1.3, sconv=True,
        pooled_transport_capacity_factor=1.15, latent_dim=width // 2,
    )


class StartRecipe:
    def __init__(self, rung: str, seed: int, shim):
        from experiments.grug.fast_track import train as upstream
        from experiments.grug.fast_track.heuristic import MoeHeuristic
        from experiments.grug.fast_track.model import GrugModelConfig
        from levanter.callbacks.watch import WatchConfig
        from levanter.grug.sharding import compact_grug_mesh
        from levanter.trainer import DEFAULT_JAX_CONFIG
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.rung, self.seed, self.shim = rung, seed, shim
        self.up = upstream
        width, _, _, _, _, batch = RUNGS[rung]
        self.batch = batch
        watch = WatchConfig(interval=10)
        upstream._apply_runtime_defaults(inline_watch_enabled=watch.is_enabled)
        for name, value in DEFAULT_JAX_CONFIG.items():
            jax.config.update(name, value)
        self.config = GrugModelConfig(**_model_kwargs(rung))
        self.policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
        self.num_steps = BASELINE_STEPS[rung]
        opt_cfg = MoeHeuristic().build_optimizer_config(num_train_steps=self.num_steps, batch_size=batch,
                                                        hidden_dim=width, seq_len=SEQ_LEN)
        self.optimizer = opt_cfg.build(self.num_steps)
        self.train_step = upstream._make_train_step(self.optimizer, self.policy, z_loss_weight=1e-4,
                                                    watch_config=watch if watch.is_enabled else None)
        self.mesh = compact_grug_mesh(expert_axis_size=8, replica_axis_size=1)
        self.batch_sharding = NamedSharding(self.mesh, P(("replica_dcn", "data", "expert"), None))
        self.eval_mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.eval_sharding = NamedSharding(self.eval_mesh, P(("replica_dcn", "data", "expert"), None))
        self.eval_batch_multiple = math.prod(self.eval_mesh.shape[name]
                                             for name in ("replica_dcn", "data", "expert"))
        self._exe = None

    # ---- contract ------------------------------------------------------------------------------
    def manifest(self) -> dict:
        width, depth, heads, local_kv, global_kv, _ = RUNGS[self.rung]
        layers = depth + depth % 2
        blocks = []
        for i in range(layers):
            is_global = (i + 1) % 4 == 0 or i == layers - 1
            att = ({"type": "full", "kv_heads": global_kv, "head_dim_k": 128, "head_dim_v": 128} if is_global else
                   {"type": "sliding", "window": 2048, "kv_heads": local_kv, "head_dim_k": 128, "head_dim_v": 128})
            att.update(k_leaf=".stacked_blocks.stacked.attn.w_k", v_leaf=".stacked_blocks.stacked.attn.w_v",
                       layer_axis=0)
            blocks.append({"attention": att})
        mlp = "stacked_blocks.stacked.mlp"
        return {
            "residual_width": width, "num_blocks": layers, "vocab_size": VOCAB, "blocks": blocks,
            "embedding_leaf": ".token_embed", "head_leaves": [".output_proj"], "lookup_tables": [".token_embed"],
            "moe_groups": [{"num_experts": 384, "top_k": 8, "expert_axis": 1, "blocks": list(range(layers)),
                            "expert_leaves": [f".{mlp}.expert_mlp.w_gate", f".{mlp}.expert_mlp.w_up",
                                              f".{mlp}.expert_mlp.w_down"]}],
        }

    def init_state(self):
        from haliax.partitioning import set_mesh

        _, model_key = jax.random.split(jax.random.PRNGKey(self.seed), 2)
        with set_mesh(self.mesh):
            init = jax.jit(lambda key: self.up.initial_state(self.config, optimizer=self.optimizer,
                                                             mp=self.policy, key=key))
            return init(model_key)

    def params(self, state):
        return state.params

    def _example(self, tokens_np):
        from levanter.data.text.examples import GrugLmExample

        toks = jax.device_put(tokens_np.astype(np.int32), self.batch_sharding)
        return jax.vmap(lambda t: GrugLmExample.causal(t, eos_id=self.shim.eos_id,
                                                       block_cross_document_attention=True))(toks)

    def compile(self, state):
        from haliax.partitioning import set_mesh

        with set_mesh(self.mesh):
            ex = self._example(self.shim.synthetic_batch(self.batch))
            self._exe = self.train_step.lower(state, ex).compile()
        return state

    def _read_completed_metrics(self, item):
        """Only independent outputs survive into the next donated-state dispatch."""
        step, loss_array, dropped, dt, bound = item
        loss = float(loss_array)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite loss after update {step}")
        if (step - 1) % 50 == 0 or step == self.num_steps:
            rec = {"step": step, "loss": loss, "step_s": dt,
                   "step_bound_s": bound, "schedule_steps": self.num_steps}
            if dropped is not None:
                rec["dropped_assignments"] = int(np.sum(np.asarray(dropped, dtype=np.int64)))
            self.shim.log(rec)

    def train(self, state):
        from haliax.partitioning import set_mesh

        if self._exe is None:
            self.compile(state)
        # These reserves derive from measured step and save durations. The extra
        # join allowance is operational headroom, not a measured loader bound.
        save_reserve_s = SAVE_RESERVE_S[self.rung]
        headroom = DeadlineHeadroom(step_prior_s=STEP_ESTIMATE_S[self.rung],
                                    save_reserve_s=save_reserve_s, join_min_s=LOADER_JOIN_MIN_S)
        step_bound_s = headroom.bounds.update_s
        join_bound_s = headroom.bounds.join_s
        submitted = completed = 0
        delayed_metrics = None
        self.shim.log({"event": "async_start", "schedule_steps": self.num_steps,
                       "device_updates_in_flight_max": 1, "raw_prefetch_depth": PREFETCH_DEPTH,
                       "save_reserve_s": save_reserve_s, "loader_join_allowance_s": join_bound_s})
        loader = BatchPrefetch(
            lambda: self.shim.next_batch(self.batch), max_batches=self.num_steps,
            depth=PREFETCH_DEPTH,
            may_fetch=lambda: headroom.can_dispatch(self.shim.time_remaining()),
        )
        start = time.monotonic()
        loader.start()
        try:
            with set_mesh(self.mesh):
                # The producer's first real request starts the external clock.
                item = loader.get(
                    headroom.fetch_timeout_s(self.shim.time_remaining(), FETCH_WAIT_CAP_S),
                    on_get=lambda batch: headroom.observe_fetch(batch.index, batch.fetch_s))
                if item is not None and not headroom.can_dispatch(self.shim.time_remaining()):
                    item = None
                    loader.request_stop()
                ex = None if item is None else self._example(item.tokens)
                while item is not None and submitted < self.num_steps:
                    if item.index != submitted:
                        raise RuntimeError(f"Expected batch {submitted}, got {item.index}")
                    if not headroom.can_dispatch(self.shim.time_remaining()):
                        break
                    dispatch_start = time.monotonic()
                    result = self._exe(state, ex)
                    submitted += 1
                    # The previous state was fully synchronized before donation.
                    # Its loss/drop outputs are independent of the donated tree.
                    if delayed_metrics is not None:
                        self._read_completed_metrics(delayed_metrics)
                        delayed_metrics = None
                    next_item = None
                    next_ex = None
                    if (submitted < self.num_steps and
                            headroom.can_dispatch(self.shim.time_remaining())):
                        next_item = loader.get(
                            headroom.fetch_timeout_s(self.shim.time_remaining(), FETCH_WAIT_CAP_S),
                            on_get=lambda batch: headroom.observe_fetch(batch.index, batch.fetch_s))
                        if next_item is not None and not headroom.can_dispatch(self.shim.time_remaining()):
                            next_item = None
                        if next_item is not None:
                            # Only the main thread touches JAX and its mesh. Host
                            # transfer/example construction overlaps the current update.
                            next_ex = self._example(next_item.tokens)
                    if next_item is None:
                        loader.request_stop()
                    # Upstream donates argument zero. Never wait on this result
                    # after passing its state to another update.
                    jax.block_until_ready(result)
                    state, metrics, _ = result
                    completed += 1
                    observed_step = int(state.step)
                    if observed_step != completed:
                        raise RuntimeError(f"Expected completed update {completed}, got {observed_step}")
                    dt = time.monotonic() - dispatch_start
                    bounds = headroom.observe_update(completed, dt)
                    step_bound_s, join_bound_s = bounds.update_s, bounds.join_s
                    delayed_metrics = (completed, metrics["train/loss"],
                                       metrics.get("moe/dropped_assignments"), dt, step_bound_s)
                    # In particular, do not retain qb_beta_per_layer or old state
                    # arrays in the delayed record: the next dispatch donates them.
                    del result, metrics
                    item, ex = next_item, next_ex
        except BaseException:
            try:
                loader.close(headroom.join_timeout_s(self.shim.time_remaining()))
            except BaseException as cleanup_error:
                # shim.log shares the pending RPC's lock. stdout is the only safe
                # diagnostic when that RPC has not joined; the parent kills the child.
                print(f"ASYNC_START_CLEANUP_FAILED: {cleanup_error}", flush=True)
            raise
        # Fail closed on an unjoined producer: no shim.log or save while its RPC
        # might still own the socket. Normal queued tails are counted and discarded.
        try:
            loader.close(headroom.join_timeout_s(self.shim.time_remaining()))
        except BaseException as cleanup_error:
            print(f"ASYNC_START_CLEANUP_FAILED: {cleanup_error}", flush=True)
            raise
        if delayed_metrics is not None:
            self._read_completed_metrics(delayed_metrics)
        jax.block_until_ready(state.params)
        save_start = time.monotonic()
        self.shim.save_final(state.params)
        self.shim.log({"event": "saved_final", "completed_steps": completed,
                       "submitted_steps": submitted, "schedule_steps": self.num_steps,
                       "fetched_batches": loader.fetched_batches,
                       "unused_fetched_rows": (loader.fetched_batches - submitted) * self.batch,
                       "peak_raw_prefetch_batches": loader.peak_reserved_batches,
                       "producer_joined": not loader.alive,
                       "loop_wall_s": save_start - start,
                       "save_s": time.monotonic() - save_start,
                       "remaining_s": self.shim.time_remaining(),
                       "step_bound_s": step_bound_s, **headroom.record()})
        gc.collect()

    def load_params(self, path):
        from haliax.partitioning import set_mesh
        from jax.sharding import NamedSharding, PartitionSpec as P

        with set_mesh(self.eval_mesh):
            template = jax.eval_shape(jax.jit(lambda k: self.up.initial_state(
                self.config, optimizer=self.optimizer, mp=self.policy, key=k).params), jax.random.PRNGKey(0))
            host = self.shim.load_final(path, template)

            def put(a, t):
                # eval_shape reports shardings on an AbstractMesh; rebind the spec to the concrete eval mesh.
                sh = getattr(t, "sharding", None)
                spec = sh.spec if isinstance(sh, NamedSharding) else P()
                return jax.device_put(np.asarray(a, dtype=t.dtype), NamedSharding(self.eval_mesh, spec))

            return jax.tree_util.tree_map(put, host, template)

    def logits(self, params, tokens):
        from haliax.partitioning import set_mesh

        with set_mesh(self.eval_mesh):
            # Admission may pass freshly initialized train-mesh params directly. The loaded eval
            # parameters already have these shardings, so this is a no-op in ordinary scoring.
            params = self.up._reshard_tree_to_mesh(params, self.eval_mesh)
            if not hasattr(self, "_logits_fn"):
                def fn(p, t):
                    from levanter.grug.attention import AttentionMask

                    # train.py's generic default is the Blackwell sonic_cute path. The pinned H100
                    # launcher explicitly uses sonic, the Hopper Triton dropless implementation.
                    model = self.up._to_dropless_local(self.policy.cast_to_compute(p),
                                                       implementation=H100_DROPLESS_IMPLEMENTATION)
                    hidden, _ = model(t, mask=AttentionMask.causal())
                    return jnp.einsum("bsh,hd->bsd", hidden, model.output_proj,
                                      preferred_element_type=jnp.float32)
                self._logits_fn = jax.jit(fn)
            tokens = np.asarray(tokens)
            if (tokens.ndim != 2 or tokens.shape[1] != SEQ_LEN or tokens.shape[0] < 1
                    or not np.issubdtype(tokens.dtype, np.integer)
                    or tokens.min() < 0 or tokens.max() >= VOCAB):
                raise ValueError("logits expects integer tokens of shape [B, 4096] within the vocabulary")
            rows = len(tokens)
            padded_rows = math.ceil(rows / self.eval_batch_multiple) * self.eval_batch_multiple
            padded = np.zeros((padded_rows, SEQ_LEN), dtype=np.int32)
            padded[:rows] = tokens
            t = jax.device_put(padded, self.eval_sharding)
            # A host result supports arbitrary B, including B=1, without attempting to slice an
            # explicitly batch-sharded device array to an indivisible leading dimension.
            host_logits = np.asarray(self._logits_fn(params, t), dtype=np.float32)
            return host_logits[:rows]


    # ---- decode (measured KV-cache check) --------------------------------------------------------
    # A plain jitted per-token decoder of the same model (decode_core.py): bf16 compute like logits(), one GPU.
    def _decode_setup(self, params):
        if getattr(self, "_dec_src", None) is params:
            return self._dec_p
        import functools

        from . import decode_core as DC

        dev = jax.devices()[0]
        cfg = self.config

        def put(a):
            # jmp's cast_to_compute casts every floating leaf to bf16; gather to host first so the single-device
            # copy does not depend on the eval mesh.
            return jax.device_put(np.asarray(a).astype(jnp.bfloat16), dev)

        b = params.stacked_blocks.stacked
        p = {
            "embed": params.token_embed, "embed_norm": params.embed_norm.weight,
            "embed_gn_down": params.embed_gated_norm.w_down, "embed_gn_up": params.embed_gated_norm.w_up,
            "rms_attn": b.rms_attn.weight, "attn_gn_down": b.attn_gated_norm.w_down,
            "attn_gn_up": b.attn_gated_norm.w_up, "wq": b.attn.w_q, "wk": b.attn.w_k, "wv": b.attn.w_v,
            "wo": b.attn.w_o, "attn_gate": b.attn.attn_gate, "sconv_k": b.attn.sconv_k.weight,
            "sconv_attn": b.sconv_attn.weight, "sconv_mlp": b.sconv_mlp.weight,
            "rms_mlp": b.rms_mlp.weight, "mlp_gn_down": b.mlp_gated_norm.w_down, "mlp_gn_up": b.mlp_gated_norm.w_up,
            "router": b.mlp.router, "router_bias": b.mlp.router_bias, "w_latent_down": b.mlp.w_latent_down,
            "latent_norm": b.mlp.latent_norm.weight, "w_latent_up": b.mlp.w_latent_up,
            "exp_w_gate": b.mlp.expert_mlp.w_gate, "exp_w_up": b.mlp.expert_mlp.w_up,
            "exp_w_down": b.mlp.expert_mlp.w_down,
            "final_norm": params.final_norm.weight, "final_gn_down": params.final_gated_norm.w_down,
            "final_gn_up": params.final_gated_norm.w_up, "out_proj": params.output_proj,
        }
        p = {k: put(v) for k, v in p.items()}
        for name in ("w_gate", "w_up", "w_down"):
            p["shared_" + name] = jnp.stack([put(getattr(e, name)) for e in b.shared])
        self._dec_cfg = DC.DecodeConfig(
            hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
            head_dim=cfg.inferred_head_dim, stored_kv_heads=cfg.stored_kv_heads, local_kv_heads=cfg.local_kv_heads,
            global_kv_heads=cfg.global_kv_heads, sliding_window=cfg.sliding_window, global_every=cfg.global_every,
            num_experts=cfg.num_experts, num_experts_per_token=cfg.num_experts_per_token,
            sconv_kernel=cfg.sconv_kernel, qk_mult=cfg.qk_mult, rope_theta=cfg.rope.theta,
            layer_norm_eps=cfg.layer_norm_eps, vocab_size=cfg.vocab_size)
        self._dec_step = jax.jit(functools.partial(DC.decode_step, cfg=self._dec_cfg), donate_argnums=(1,))
        self._dec_dev, self._dec_p, self._dec_src = dev, p, params
        return p

    def decode_init(self, params, batch, max_len):
        from . import decode_core as DC

        p = self._decode_setup(params)
        self._dec_max_len = max_len
        return jax.device_put(DC.init_cache(p, self._dec_cfg, batch, max_len, jnp.bfloat16), self._dec_dev)

    def decode_step(self, params, cache, tokens):
        p = self._decode_setup(params)
        return self._dec_step(p, cache, jax.device_put(jnp.asarray(tokens, dtype=jnp.int32), self._dec_dev))

    def decode_save(self, cache):
        """What shim.save_cache writes: global caches trimmed to the filled positions, bf16 kept as its bits."""
        from . import decode_core as DC

        return DC.cache_to_host(cache, self._dec_max_len)

    def decode_resume(self, params, path, batch, max_len):
        from . import decode_core as DC

        p = self._decode_setup(params)
        self._dec_max_len = max_len
        with np.load(path, allow_pickle=False) as z:
            host = {key.split("|", 1)[1][2:-2]: z[key] for key in z.files}   # "00007|['k3__bf16']" -> "k3__bf16"
        template = DC.init_cache(p, self._dec_cfg, batch, max_len, jnp.bfloat16)
        return jax.device_put(DC.cache_from_host(host, template), self._dec_dev)

def build(rung: str, seed: int, shim) -> StartRecipe:
    return StartRecipe(rung, seed, shim)
