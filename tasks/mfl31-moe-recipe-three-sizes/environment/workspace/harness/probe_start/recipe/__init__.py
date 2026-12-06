"""The Start recipe (Marin fast_track MoE at d8327f5fcf) with a synchronous training loop, used to time a node.

The model, initializer, optimizer heuristic and train step are imported unchanged from the frozen snapshot
(`experiments.grug.fast_track`); only the loop around them is new: data comes from `shim.next_batch`, the original
data-matched schedule remains fixed per rung, and the external deadline truncates training. It uses two shim
facilities: `eos_id` and `load_final(path, template)`.
"""

from __future__ import annotations

import gc
import math
import time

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
# Initial conservative step estimate only; it never determines the optimizer schedule.
STEP_ESTIMATE_S = {"d512": 0.224, "d768": 0.398, "d1024": 1.379}
# Provisional operational headroom, not a measured save guarantee.
SAVE_RESERVE_S = {"d512": 10.0, "d768": 15.0, "d1024": 40.0}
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

    def train(self, state):
        from haliax.partitioning import set_mesh

        step_bound_s = STEP_ESTIMATE_S[self.rung]
        completed_steps = 0
        with set_mesh(self.mesh):
            exe = self._exe or self.train_step.lower(state, self._example(self.shim.synthetic_batch(self.batch))).compile()
            for step in range(self.num_steps):
                # The first real next_batch call starts the clock. Some shims return zero before t0,
                # so only use the prefetch check after at least one update has completed.
                if completed_steps and self.shim.time_remaining() < 2.0 * step_bound_s + SAVE_RESERVE_S[self.rung]:
                    self.shim.log({"event": "early_stop", "completed_steps": completed_steps})
                    break
                t = time.monotonic()
                ex = self._example(self.shim.next_batch(self.batch))
                # A slow data transfer also spends the parent's budget. Do not enqueue an update
                # if that transfer consumed the space reserved for finishing work and saving.
                if self.shim.time_remaining() < step_bound_s + SAVE_RESERVE_S[self.rung]:
                    self.shim.log({"event": "stop_after_fetch", "completed_steps": completed_steps,
                                   "unused_fetched_rows": self.batch})
                    break
                result = exe(state, ex)
                # Loss may become ready before the optimizer outputs; synchronize every output.
                jax.block_until_ready(result)
                state, metrics, _ = result
                loss = float(metrics["train/loss"])
                if not math.isfinite(loss):
                    self.shim.log({"event": "nonfinite", "completed_steps": completed_steps, "loss": loss})
                    raise FloatingPointError(f"non-finite loss after update {completed_steps + 1}")
                completed_steps = int(state.step)
                if completed_steps != step + 1:
                    raise RuntimeError(f"Expected completed update {step + 1}, got {completed_steps}")
                dt = time.monotonic() - t
                step_bound_s = max(step_bound_s, dt)
                if step % 50 == 0 or step == self.num_steps - 1:
                    rec = {"step": completed_steps, "loss": loss, "step_s": dt,
                           "step_bound_s": step_bound_s, "schedule_steps": self.num_steps}
                    if "moe/dropped_assignments" in metrics:
                        rec["dropped_assignments"] = float(np.sum(np.asarray(metrics["moe/dropped_assignments"],
                                                                             dtype=np.int64)))
                    self.shim.log(rec)
        jax.block_until_ready(state.params)
        save_start = time.monotonic()
        self.shim.save_final(state.params)
        self.shim.log({"event": "saved_final", "completed_steps": completed_steps,
                       "save_s": time.monotonic() - save_start,
                       "remaining_s": self.shim.time_remaining()})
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


def build(rung: str, seed: int, shim) -> StartRecipe:
    return StartRecipe(rung, seed, shim)
