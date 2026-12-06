"""Dropless latent-MoE pretraining with lexical features and document-local prediction heads."""
from __future__ import annotations

from dataclasses import dataclass, replace
import functools
import gc
import math
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding, PartitionSpec as P, reshard
from levanter.grug.sharding import compact_grug_mesh
from levanter.trainer import DEFAULT_JAX_CONFIG

from ..common.deadline import DeadlineHeadroom
from ..common.loss import language_loss
from ..common.rename import _drop_token_types
from .model import RecipeModelConfig, Transformer, _BATCH_AXES
from .pointer import KEY_WIDTH, RANK as POINTER_RANK, training_masses
from ..common.optim import DynamicOptState, compute_schedule_hyperparams, eval_step_lrs, init_optimizer_state, optimizer_step
from ..common.prefetch import BatchPrefetch
from .style import STATE as STYLE_STATE

SEQ_LEN = 4096
VOCAB = 16384

# Per-rung configuration:
# (width, depth, heads, local_kv, global_kv, lat, inter, sh_inter, win, global_every, batch, remat_mode)
RUNG_SPECS = {
    "d512":  (512,  6,  4, 1, 1, 192, 384, 384, 1792, 2, 128, "none"),
    "d768":  (768,  8,  6, 1, 1, 256, 640, 640, 1920, 3, 128, "none"),
    "d1024": (1024, 12, 8, 2, 2, 384, 512, 576, 1664, 4, 128, "dots_1"),
}

STEP_PRIOR_S = {"d512": 0.145, "d768": 0.275, "d1024": 1.200}
SAVE_RESERVE_S = {"d512": 4.5, "d768": 10.0, "d1024": 30.0}
CHECKPOINT_PROGRESS = (0.70, 0.94)
FALLBACK_BUDGET_S = {"d512": 465.0, "d768": 2850.0, "d1024": 12400.0}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TrainState:
    step: jax.Array
    params: Transformer
    ema_params: Transformer
    opt_state: DynamicOptState
    pending_qb_betas: jax.Array
    qb_lo: jax.Array
    qb_hi: jax.Array
    token_counts: jax.Array


def _apply_qb_betas(model: Transformer, qb_betas: jax.Array) -> Transformer:
    new_bias = -qb_betas
    shape = new_bias.shape
    if model.config.hidden_dim == 1024:
        # A separate additive constant is unidentifiable in each group. Fix its origin
        # in FP32 before casting to compute precision or measuring the following quantile.
        new_bias = new_bias.reshape(shape[0], 8, -1)
    new_bias = (new_bias - new_bias.mean(axis=-1, keepdims=True)).reshape(shape)
    return eqx.tree_at(lambda t: t.stacked_blocks.stacked.mlp.router_bias, model, new_bias)


def _make_model_config(rung: str) -> RecipeModelConfig:
    width, depth, heads, lkv, gkv, lat, inter, sh_inter, win, g_ev, _batch, remat = RUNG_SPECS[rung]
    return RecipeModelConfig(
        vocab_size=VOCAB,
        hidden_dim=width,
        num_layers=depth,
        num_heads=heads,
        local_kv_heads=lkv,
        global_kv_heads=gkv,
        head_dim=128 if rung=="d1024" else 128,
        latent_dim=lat,
        intermediate_dim=inter,
        shared_intermediate_dim=sh_inter,
        num_shared_experts=2,
        private_dim=64 if rung == "d1024" else 0,
        num_experts=768 if rung=="d1024" else 512,
        num_experts_per_token=8,
        max_seq_len=SEQ_LEN,
        sliding_window=win,
        global_every=g_ev,
        qk_mult=1.3,
        embed_init_std=None,
        use_pko=True,
        use_block_attn_res=True,
        remat_mode=remat,
    )


class Recipe:
    def __init__(self, rung: str, seed: int, shim):
        for name, value in DEFAULT_JAX_CONFIG.items():
            jax.config.update(name, value)
        self.rung, self.seed, self.shim = rung, seed, shim
        width, _, _, _, _, _, _, _, _, _, batch, _ = RUNG_SPECS[rung]
        self.width = width
        self.batch = batch
        self.config = _make_model_config(rung)
        self.eval_config=replace(self.config,num_experts_per_token={"d512":11,"d768":10,"d1024":12}[rung],extra_vote_weight={'d512': 0.5, 'd768': 1.0, 'd1024': 0.5}[rung],extra_group_mode=1 if rung=="d1024" else 0,pattern_gain=1. if rung=="d512" else 0.,pattern_keep=1.0)
        self.policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
        self.mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
        self.batch_sharding = NamedSharding(self.mesh, P(_BATCH_AXES, None))
        self.scalar_sharding = NamedSharding(self.mesh, P(None))
        self.eval_batch_multiple = math.prod(self.mesh.shape[name] for name in _BATCH_AXES)
        self._exe = None
        self._measured_step_s = STEP_PRIOR_S[rung]

    def manifest(self) -> dict:
        cfg = self.config
        blocks = []
        for i in range(cfg.num_layers):
            is_global = (i + 1) % cfg.global_every == 0 or i == cfg.num_layers - 1
            heads = cfg.global_kv_heads if is_global else cfg.local_kv_heads
            window = SEQ_LEN if is_global else cfg.sliding_window
            kv = 2 * heads * cfg.head_dim * window
            # Three preceding inputs of the key convolution and of both branch-output convolutions.
            history = (cfg.sconv_kernel - 1) * (cfg.stored_kv_heads * cfg.head_dim + 2 * cfg.hidden_dim)
            # A global layer holds the newest key's unshifted half until the following position.
            pending = heads * (cfg.head_dim // 2) if is_global else 0
            pointer_cache = (SEQ_LEN * KEY_WIDTH + POINTER_RANK) if i == cfg.num_layers - 1 else 0
            token_ids = SEQ_LEN if i == 0 else 0
            counters = 3 if i == 0 else 0
            style_state = STYLE_STATE if i == cfg.num_layers - 1 else 0
            state = kv + history + pending + pointer_cache + token_ids + counters + style_state
            blocks.append({"attention": {
                "type": "generic", "cache_elems_per_token": state / SEQ_LEN,
                "kv_heads": heads, "window": window, "head_dim_k": cfg.head_dim, "head_dim_v": cfg.head_dim,
                "k_leaf": ".stacked_blocks.stacked.attn.w_k", "v_leaf": ".stacked_blocks.stacked.attn.w_v",
                "layer_axis": 0, "kv_elems": kv, "conv_state_elems": history, "pending_key_elems": pending,
                "pointer_cache_elems": pointer_cache, "copy_history_elems": token_ids, "counter_elems": counters, "style_state_elems": style_state,
            }})
        mlp = "stacked_blocks.stacked.mlp"
        return {
            "residual_width": cfg.hidden_dim,
            "num_blocks": cfg.num_layers,
            "vocab_size": cfg.vocab_size,
            "blocks": blocks,
            "embedding_leaf": ".token_embed",
            "head_leaves": [".output_proj"],
            "lookup_tables": [".token_embed", ".ngram_token_embed", ".layer_token_embed", ".style.lexical_table"],
            "moe_groups": [
                {
                    "num_experts": cfg.num_experts,
                    "top_k": self.eval_config.num_experts_per_token,
                    "training_top_k": cfg.num_experts_per_token,
                    "expert_axis": 1,
                    "blocks": list(range(cfg.num_layers)),
                    "expert_leaves": [
                        f".{mlp}.expert_mlp.w_gate",
                        f".{mlp}.expert_mlp.w_up",
                        f".{mlp}.expert_mlp.w_down",
                    ],
                }
            ],
        }

    def init_state(self) -> TrainState:
        _, model_key = jax.random.split(jax.random.PRNGKey(self.seed), 2)
        cfg = self.config
        policy = self.policy

        @jax.jit
        def _init(key):
            params = policy.cast_to_param(Transformer.init(cfg, key=key))
            return TrainState(
                step=reshard(jnp.array(0, dtype=jnp.int32), P()),
                params=params,
                ema_params=jax.tree.map(jnp.copy, params),
                opt_state=init_optimizer_state(params),
                pending_qb_betas=reshard(jnp.zeros((cfg.num_layers, cfg.num_experts), dtype=jnp.float32), P()),
                qb_lo=reshard(jnp.full((cfg.num_layers,), -8.0, dtype=jnp.float32), P()),
                token_counts=reshard(jnp.zeros((VOCAB,), dtype=jnp.float32), P()),
                qb_hi=reshard(jnp.full((cfg.num_layers,), 8.0, dtype=jnp.float32), P()),
            )

        with set_mesh(self.mesh):
            return _init(model_key)

    def _export(self, ema_params: Transformer, qb_betas: jax.Array) -> Transformer:
        """Evaluation weights: the averaged model with its balancing biases, rounded to FP16."""
        if not hasattr(self, "_export_fn"):
            self._export_fn = jax.jit(
                lambda e, b: jax.tree.map(lambda a: a.astype(jnp.float16), e if self.width == 1024 else _apply_qb_betas(e, b))
            )
        with set_mesh(self.mesh):
            return self._export_fn(ema_params, qb_betas)

    def params(self, state: TrainState) -> Transformer:
        return self._export(state.ema_params, state.pending_qb_betas)

    def _build_step_fn(self):
        policy = self.policy
        eos_id = int(self.shim.eos_id)
        bos_id = int(self.shim.bos_id)
        # Augmentation belongs to the fixed data stream. Only parameter initialization
        # depends on the run seed; the step count selects each successive draw.
        drop_key = jax.random.key(7920)

        @functools.partial(jax.jit, donate_argnums=(0,))
        def _step(
            state: TrainState,
            raw_u16: jax.Array,
            hp_vec: jax.Array,
        ):
            muon_lr, adam_lr, wd, beta2, eps, ema_b = (
                hp_vec[0], hp_vec[1], hp_vec[2], hp_vec[3], hp_vec[4], hp_vec[5]
            )
            t_i32 = raw_u16.astype(jnp.int32)
            # Count only tokens as served, before any type permutation. These counts
            # are discarded with the optimizer and are never used by the decoder.
            served = reshard(t_i32, P(None, None))
            batch_counts = jnp.zeros(VOCAB, jnp.float32).at[served.reshape(-1)].add(1.)
            token_counts = state.token_counts + reshard(batch_counts, P())
            t_i32 = reshard(_drop_token_types(served, token_counts, jax.random.fold_in(drop_key, state.step),
                                               eos_id, bos_id), P(_BATCH_AXES, None))
            is_eos = (t_i32 == eos_id).astype(jnp.int32)
            seg_ids = jnp.cumsum(is_eos, axis=-1) - is_eos
            labels = jnp.pad(t_i32[:, 1:], ((0, 0), (0, 1)))
            pos_mask = reshard((jnp.arange(SEQ_LEN) < (SEQ_LEN - 1)).astype(jnp.float32)[None, :], P(None, None))
            lw = reshard((t_i32 != eos_id).astype(jnp.float32) * pos_mask, P(_BATCH_AXES, None))
            labels = reshard(labels, P(_BATCH_AXES, None))

            qb_params = _apply_qb_betas(state.params, state.pending_qb_betas)

            def loss_fn(p: Transformer):
                cp = policy.cast_to_compute(p)
                features = cp.copy_head.features_for_training(t_i32)
                hid, qb_b, n_lo, n_hi = cp.forward_train(t_i32, seg_ids, state.qb_lo, state.qb_hi, features)
                hid = cp.style.train_read(hid, t_i32)
                ids, boost = cp.copy_head(hid, features)
                masses = training_masses(cp.pointer, hid, t_i32, labels)
                loss = language_loss(hid, cp.output_proj, labels, lw, ids, boost, masses)
                return loss, (qb_b, n_lo, n_hi)

            (loss, (qb_b, n_lo, n_hi)), grads = jax.value_and_grad(loss_fn, has_aux=True)(qb_params)
            updates, next_opt = optimizer_step(
                grads,
                state.opt_state,
                qb_params,
                muon_lr=muon_lr,
                adam_lr=adam_lr,
                wd=wd,
                beta1=0.90,
                beta2=beta2,
                eps=eps,
            )
            new_params = optax.apply_updates(qb_params, updates)
            next_step = state.step + jnp.array(1, dtype=jnp.int32)
            ema_alpha = jnp.maximum(1.0 - ema_b, 1.0 / next_step.astype(jnp.float32))
            # Export a routing threshold averaged on the same clock as its projection.
            qb_ema = state.ema_params if self.width == 1024 else _apply_qb_betas(state.ema_params, state.pending_qb_betas)
            new_ema = jax.tree.map(lambda e, p: (1.0 - ema_alpha) * e + ema_alpha * p, qb_ema, new_params)

            next_state = TrainState(
                step=next_step,
                params=new_params,
                ema_params=new_ema,
                opt_state=next_opt,
                pending_qb_betas=(0.5 * qb_b + 0.5 * state.pending_qb_betas) if self.width == 1024 else qb_b,
                qb_lo=n_lo,
                qb_hi=n_hi,
                token_counts=token_counts,
            )
            return next_state, loss

        return _step

    def compile(self, state: TrainState) -> TrainState:
        with set_mesh(self.mesh):
            step_fn = self._build_step_fn()
            syn_np = self.shim.synthetic_batch(self.batch)
            syn = jax.device_put(syn_np, self.batch_sharding)
            hp_np = np.array([0.01, 0.002, 0.02, 0.995, 1e-16, 0.97], dtype=np.float32)
            hp0 = jax.device_put(hp_np, self.scalar_sharding)
            self._exe = step_fn.lower(state, syn, hp0).compile()
            memory = self._exe.memory_analysis()
            if memory is not None:
                allocated = memory.argument_size_in_bytes + memory.output_size_in_bytes + memory.temp_size_in_bytes - memory.alias_size_in_bytes
                print(f"Compiled training step: {allocated / 2**30:.2f} GiB per device", flush=True)

            # The probe steps consume the donated buffers of the initial state.
            probe_state = state
            del state
            for _ in range(2):
                probe_state, ploss = self._exe(probe_state, syn, hp0)
                jax.block_until_ready((probe_state, ploss))
            dts = []
            for _ in range(5):
                t0 = time.monotonic()
                probe_state, ploss = self._exe(probe_state, syn, hp0)
                next_syn = jax.device_put(syn_np, self.batch_sharding)
                next_hp = jax.device_put(hp_np, self.scalar_sharding)
                jax.block_until_ready((probe_state, ploss))
                dts.append(time.monotonic() - t0)
                syn, hp0 = next_syn, next_hp
            self._measured_step_s = float(np.median(dts))
            jax.tree.map(lambda x: x.delete() if isinstance(x, jax.Array) else None, probe_state)
            del probe_state, syn, hp0
            gc.collect()
        # Initialisation depends on the seed alone, so the untouched state is recreated on the devices. A host copy
        # of every expert with its average and optimizer moments would need far more RAM than the model itself.
        return self.init_state()

    def train(self, state: TrainState) -> None:
        if self._exe is None:
            state = self.compile(state)

        budget_s = float(self.shim.budget())
        if budget_s <= 0.0:
            budget_s = FALLBACK_BUDGET_S[self.rung]
        save_reserve_s = SAVE_RESERVE_S[self.rung]
        step_prior_s = self._measured_step_s
        trainable_s = max(10.0, budget_s - save_reserve_s - 2.0 * step_prior_s)
        expected_steps = max(100, int(trainable_s / step_prior_s))
        max_batches = min(7_000_000, int(expected_steps * 2.5) + 256)

        hp = compute_schedule_hyperparams(
            expected_steps=expected_steps,
            batch_size=self.batch,
            hidden_dim=self.width,
            seq_len=SEQ_LEN,
            min_lr_ratio=0.0,
        )
        headroom = DeadlineHeadroom(
            step_prior_s=step_prior_s,
            save_reserve_s=save_reserve_s,
            join_min_s=0.5,
            window=32,
            update_margin=1.20,
        )
        self.shim.log({
            "event": "train_plan",
            "budget_s": budget_s,
            "measured_step_s": step_prior_s,
            "expected_steps": expected_steps,
            "peak_muon_lr": hp.peak_muon_lr,
            "peak_adam_lr": hp.peak_adam_lr,
            "beta2": hp.beta2,
        })

        loader = BatchPrefetch(
            lambda: self.shim.next_batch(self.batch),
            max_batches=max_batches,
            depth=2,
            may_fetch=lambda: headroom.can_dispatch(self.shim.time_remaining()),
        )

        gc.collect()
        gc.disable()
        submitted = completed = 0
        checkpoints = 0
        delayed = None
        early_dts: list[float] = []
        loop_start = time.monotonic()
        loader.start()
        try:
            with set_mesh(self.mesh):
                def _pack_hp_dev(step_idx: int, rem_s: float):
                    elapsed_s = max(0.0, budget_s - rem_s)
                    time_prog = elapsed_s / trainable_s
                    step_prog = (step_idx + 1) / expected_steps
                    prog = step_prog if step_prog < hp.warmup_frac else max(step_prog, time_prog)
                    mlr, alr, wd_v = eval_step_lrs(hp, prog)
                    ema_b = min(0.995, max(0.96, 1.0 - 1.0 / max(25.0, 0.012 * expected_steps)))
                    arr = np.array([mlr, alr, wd_v, hp.beta2, hp.epsilon, ema_b], dtype=np.float32)
                    return jax.device_put(arr, self.scalar_sharding), mlr

                item = loader.get(
                    headroom.fetch_timeout_s(self.shim.time_remaining(), 5.0),
                    on_get=lambda b: headroom.observe_fetch(b.index, b.fetch_s),
                )
                if item is not None and not headroom.can_dispatch(self.shim.time_remaining()):
                    item = None
                    loader.request_stop()
                dev_toks = None if item is None else jax.device_put(item.tokens, self.batch_sharding)
                dev_hp, cur_mlr = (None, 0.0) if item is None else _pack_hp_dev(0, self.shim.time_remaining())

                while item is not None:
                    if not headroom.can_dispatch(self.shim.time_remaining()):
                        break

                    t_disp = time.monotonic()
                    state, loss_arr = self._exe(state, dev_toks, dev_hp)
                    submitted += 1

                    if delayed is not None:
                        d_step, d_loss, d_dt, d_mlr = delayed
                        lv = float(d_loss)
                        if not math.isfinite(lv):
                            raise FloatingPointError(f"non-finite loss at step {d_step}")
                        if (d_step - 1) % 100 == 0:
                            self.shim.log({"step": d_step, "loss": lv, "step_s": d_dt, "muon_lr": d_mlr})
                        delayed = None

                    next_item = None
                    next_toks = None
                    next_hp, next_mlr = None, 0.0
                    rem_after_disp = self.shim.time_remaining()
                    if submitted < max_batches and headroom.can_dispatch(rem_after_disp):
                        next_item = loader.get(
                            headroom.fetch_timeout_s(rem_after_disp, 5.0),
                            on_get=lambda b: headroom.observe_fetch(b.index, b.fetch_s),
                        )
                        rem_after_get = self.shim.time_remaining()
                        if next_item is not None and not headroom.can_dispatch(rem_after_get):
                            next_item = None
                        if next_item is not None:
                            next_toks = jax.device_put(next_item.tokens, self.batch_sharding)
                            # Predict remaining time at start of next step by subtracting current step estimate
                            est_rem_next = max(0.0, rem_after_get - max(0.0, step_prior_s - (time.monotonic() - t_disp)))
                            next_hp, next_mlr = _pack_hp_dev(submitted, est_rem_next)
                    if next_item is None:
                        loader.request_stop()

                    jax.block_until_ready((state, loss_arr))
                    completed += 1
                    dt = time.monotonic() - t_disp
                    headroom.observe_update(completed, dt)
                    if completed <= 12:
                        early_dts.append(dt)
                        if completed == 12:
                            real_s = float(np.median(early_dts[2:]))
                            step_prior_s = real_s
                            headroom.step_prior_s = real_s
                            trainable_s = max(10.0, budget_s - save_reserve_s - 2.0 * real_s)
                            expected_steps = max(100, int(trainable_s / real_s))
                            hp = compute_schedule_hyperparams(
                                expected_steps=expected_steps,
                                batch_size=self.batch,
                                hidden_dim=self.width,
                                seq_len=SEQ_LEN,
                                min_lr_ratio=0.0,
                            )
                            self.shim.log({
                                "event": "recalibrated_schedule",
                                "real_step_s": real_s,
                                "expected_steps": expected_steps,
                                "peak_muon_lr": hp.peak_muon_lr,
                            })
                    delayed = (completed, loss_arr, dt, cur_mlr)
                    item, dev_toks, dev_hp, cur_mlr = next_item, next_toks, next_hp, next_mlr

                    if checkpoints < len(CHECKPOINT_PROGRESS) and completed > 12:
                        rem_now = self.shim.time_remaining()
                        due = (budget_s - rem_now) >= CHECKPOINT_PROGRESS[checkpoints] * trainable_s
                        if due and rem_now > (6.0, 3.0)[checkpoints] * save_reserve_s:
                            # A checkpoint of the averaged weights is the model if the final save cannot finish, and
                            # it measures what a save costs on this node. The first one includes compiling the export.
                            mid_s = self._save(state)
                            estimate = 1.85 * mid_s + 2.5
                            if checkpoints == 0:
                                save_reserve_s = max(0.5 * save_reserve_s, min(4.0 * save_reserve_s, estimate))
                            else:
                                save_reserve_s = max(save_reserve_s, estimate)
                            checkpoints += 1
                            headroom.save_reserve_s = save_reserve_s
                            trainable_s = max(10.0, budget_s - save_reserve_s - 2.0 * step_prior_s)
                            self.shim.log({"event": "checkpoint", "save_s": mid_s, "save_reserve_s": save_reserve_s,
                                           "completed_steps": completed})
                            if item is not None:
                                dev_hp, cur_mlr = _pack_hp_dev(submitted, self.shim.time_remaining())
        except BaseException:
            gc.enable()
            try:
                loader.close(headroom.join_timeout_s(self.shim.time_remaining()))
            except BaseException as ce:
                print(f"CLEANUP_ERR: {ce}", flush=True)
            raise

        try:
            loader.close(max(0.25, headroom.join_timeout_s(self.shim.time_remaining())))
        except Exception as ce:
            # The final save is attempted regardless: it is atomic, and it does not use the batch channel. If it
            # cannot finish, the last checkpoint remains the model.
            print(f"CLEANUP_ERR: {ce}", flush=True)

        if delayed is not None:
            d_step, d_loss, d_dt, d_mlr = delayed
            lv = float(d_loss)
            if not math.isfinite(lv):
                gc.enable()
                raise FloatingPointError(f"non-finite loss at step {d_step}")
            self.shim.log({"step": d_step, "loss": lv, "step_s": d_dt, "muon_lr": d_mlr})

        t_save = time.monotonic()
        save_s = self._save(state)
        gc.enable()
        self.shim.log({
            "event": "saved_final",
            "completed_steps": completed,
            "expected_steps": expected_steps,
            "loop_wall_s": t_save - loop_start,
            "save_s": save_s,
            "save_reserve_s": save_reserve_s,
            "remaining_s": self.shim.time_remaining(),
        })
        gc.collect()

    def _save(self, state: TrainState) -> float:
        start = time.monotonic()
        host = jax.device_get(self._export(state.ema_params, state.pending_qb_betas))
        self.shim.save_final(host)
        return time.monotonic() - start

    def load_params(self, path):
        with set_mesh(self.mesh):
            template = jax.eval_shape(
                jax.jit(lambda k: Transformer.init(self.config, key=k)),
                jax.random.PRNGKey(0),
            )
            host = self.shim.load_final(path, template)

            def put(a, t):
                sh = getattr(t, "sharding", None)
                spec = sh.spec if isinstance(sh, NamedSharding) else P()
                return jax.device_put(np.asarray(a), NamedSharding(self.mesh, spec))

            return jax.tree.map(put, host, template)

    def _inference(self, params, device_count):
        from .inference import Inference

        if getattr(self, "_inference_params", None) is not params or self._inference_size != device_count:
            self._engine = Inference(params, self.eval_config, jax.devices()[:device_count])
            self._inference_params, self._inference_size = params, device_count
        return self._engine

    def logits(self, params: Transformer, tokens):
        tokens = np.asarray(tokens)
        if (
            tokens.ndim != 2
            or tokens.shape[1] != SEQ_LEN
            or tokens.shape[0] < 1
            or not np.issubdtype(tokens.dtype, np.integer)
            or tokens.min() < 0
            or tokens.max() >= VOCAB
        ):
            raise ValueError("logits expects integer tokens of shape [B, 4096] within the vocabulary")
        tokens = tokens.astype(np.int32, copy=False)
        rows = len(tokens)
        devices = len(jax.devices())
        engine = self._inference(params, devices)
        result = np.empty((rows, SEQ_LEN, VOCAB), dtype=np.float32) if rows > devices else None
        for start in range(0, rows, devices):
            chunk = tokens[start : start + devices]
            padded = np.pad(chunk, ((0, devices - len(chunk)), (0, 0)))
            out = engine.full(engine.p, jax.device_put(padded, engine.row_shard))
            host = np.asarray(out, dtype=np.float32)[: len(chunk)]
            if result is None:
                return host
            result[start : start + len(chunk)] = host
        return result

    def decode_init(self, params, batch, max_len):
        if batch < 1 or max_len < 1:
            raise ValueError("decoding requires a positive batch size and context length")
        return self._inference(params, 1).init_cache(batch, max_len)

    def decode_step(self, params, cache, tokens):
        return self._inference(params, 1).decode(cache, tokens)

    def decode_save(self, cache):
        position = int(cache["pos"])
        grows = lambda name: name[0] in "kv" or name in ("tokens", "ptr_keys")
        return {name: np.asarray(a)[:, :position] if grows(name) else np.asarray(a) for name, a in cache.items()}

    def decode_resume(self, params, path, batch, max_len):
        template = self.decode_init(params, batch, max_len)
        host = self.shim.load_cache(path, template)

        def restore(a, like):
            if a.shape != like.shape:
                a = np.pad(a, [(0, full - saved) for saved, full in zip(a.shape, like.shape, strict=True)])
            return jax.device_put(a, like.sharding)

        return jax.tree.map(restore, host, template)


def build(rung: str, seed: int, shim) -> Recipe:
    return Recipe(rung, seed, shim)
