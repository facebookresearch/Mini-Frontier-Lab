"""An original, deliberately simple shared-band adaptive-depth model.

The first pass is the ordinary Hugging Face Qwen computation. An optional
second traversal runs only the selected subsequence through the same band.
Second-pass attention sees selected tokens only, in original position order.
This is *not* cross-depth or duo-causal attention. Off mode delegates the
ordinary model's hidden-state forward without any custom layer execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers.masking_utils import create_causal_mask


@dataclass(frozen=True)
class LoopConfig:
    band_start: int
    band_end: int
    max_depth: int = 2
    threshold: float = 0.0
    initial_continue_bias: float = 0.0
    schema: str = "looped-qwen.simple-band/v1"

    def validate(self, layers: int) -> None:
        if not (0 <= self.band_start < self.band_end <= layers):
            raise ValueError("Loop band must be a nonempty half-open layer range")
        if self.max_depth != 2:
            raise ValueError("The supplied starter implements maximum depth two")


@dataclass
class HiddenOutput:
    hidden_states: torch.Tensor
    shallow_hidden: torch.Tensor | None
    halt_logits: torch.Tensor | None
    depth_trace: torch.Tensor
    selected_depth: torch.Tensor
    auxiliary_loss: torch.Tensor | None = None
    router_statistics: dict | None = None
    past_key_values: Any = None
    trace_semantics: str = "depth used to compute logits at this input-token position"


class LoopedQwen(nn.Module):
    """Full-weight native Qwen plus a tiny learned continue head.

    ``deep`` is the aligned training path: every nonpadding token executes the
    second pass. ``adaptive`` physically compacts selected rows before the
    second traversal; no dense second pass is concealed behind depth-one
    reports. Adaptive execution is an inference reference, not an FSDP training
    path. No-cache forward is intentionally separate from cached serving.
    """

    def __init__(self, base_model: nn.Module, band_start: int | None = None,
                 band_end: int | None = None, *, loop_config: LoopConfig | None = None):
        super().__init__()
        if not hasattr(base_model, "model") or not hasattr(base_model.model, "layers"):
            raise TypeError("Expected a native Qwen causal LM with model.layers")
        self.base_model = base_model
        cfg = base_model.config
        if cfg.model_type not in ("qwen3", "qwen3_moe"):
            raise ValueError("Only dense Qwen3 and Qwen3-MoE are supported")
        n = len(base_model.model.layers)
        if loop_config is None:
            default = (12, 24) if n == 40 else (16, 32) if n == 48 else (n // 3, 2 * n // 3)
            loop_config = LoopConfig(default[0] if band_start is None else band_start,
                                     default[1] if band_end is None else band_end)
        loop_config.validate(n)
        self.loop_config = loop_config
        types = getattr(cfg, "layer_types", ["full_attention"] * n)
        if any(t != "full_attention" for t in types):
            raise ValueError("The simple starter only supports all-full-attention configurations")
        self.continue_head = nn.Linear(cfg.hidden_size, 1, bias=True)
        self.continue_head.to(device=base_model.model.embed_tokens.weight.device,
                              dtype=base_model.model.embed_tokens.weight.dtype)
        self.reset_loop_parameters()
        self._mask_parameters = inspect.signature(create_causal_mask).parameters
        self._cached_model_type = cfg.model_type
        self.parameter_report(enforce=True)

    @property
    def config(self):
        return self.base_model.config

    @property
    def lm_head(self):
        return self.base_model.lm_head

    @property
    def decoder_layers(self):
        return self.base_model.model.layers

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs or {"use_reentrant": False})

    def gradient_checkpointing_disable(self):
        self.base_model.gradient_checkpointing_disable()

    def reset_loop_parameters(self):
        """Call after to_empty when the wrapper was constructed on meta."""
        nn.init.zeros_(self.continue_head.weight)
        nn.init.constant_(self.continue_head.bias, self.loop_config.initial_continue_bias)

    def parameter_report(self, enforce=False):
        base = sum(p.numel() for p in self.base_model.parameters())
        added = sum(p.numel() for p in self.continue_head.parameters())
        report = {"base_parameters": base, "added_parameters": added,
                  "added_fraction": added / base, "all_parameters": base + added,
                  "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)}
        if enforce and added > .03 * base:
            raise ValueError("Added trainable modules exceed the three-percent cap")
        return report

    def _mask(self, x, valid, position_ids):
        # Transformers renamed input_embeds in v5. We preserve the native mask
        # builder in either supported API instead of recreating attention math.
        kw = {"config": self.config, "attention_mask": valid, "past_key_values": None,
              "position_ids": position_ids}
        kw["inputs_embeds" if "inputs_embeds" in self._mask_parameters else "input_embeds"] = x
        if "cache_position" in self._mask_parameters:
            kw["cache_position"] = torch.arange(x.shape[1], device=x.device)
        return create_causal_mask(**kw)

    def _layout(self, x, valid, position_ids):
        return {"attention_mask": self._mask(x, valid, position_ids),
                "position_ids": position_ids,
                "position_embeddings": self.base_model.model.rotary_emb(x, position_ids),
                "past_key_values": None, "use_cache": False,
                "cache_position": torch.arange(x.shape[1], device=x.device)}

    def _layers(self, x, start, end, layout):
        for layer in self.decoder_layers[start:end]:
            x = layer(x, **layout)
            if isinstance(x, tuple):
                x = x[0]
        return x

    def _continue_logits(self, first_band):
        x = first_band.float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return self.continue_head(x.to(first_band.dtype)).squeeze(-1).float()

    def _selected_second_pass(self, first_band, selected, position_ids):
        # One compact sequence per original row avoids padding-dependent
        # execution claims. Original positions remain the RoPE coordinates.
        pieces = []
        a, b = self.loop_config.band_start, self.loop_config.band_end
        for row in range(first_band.shape[0]):
            ids = torch.nonzero(selected[row], as_tuple=False).flatten()
            if ids.numel() == 0:
                pieces.append(first_band[row])
                continue
            compact = first_band[row:row + 1].index_select(1, ids)
            positions = position_ids[row:row + 1].index_select(1, ids)
            valid = torch.ones(compact.shape[:2], dtype=torch.bool, device=compact.device)
            # Causality follows compact order; RoPE uses original positions.
            layout = self._layout(compact, valid, positions)
            deeper = self._layers(compact, a, b, layout)
            pieces.append(first_band[row].index_copy(0, ids, deeper[0]))
        return torch.stack(pieces, dim=0)

    @contextmanager
    def _router_records(self):
        """Capture tensors only; no extra checkpointed autograd operations.

        Computing statistics inside a forward hook would alter the operations
        seen during activation recomputation after the hook is removed.
        """
        records = []
        handles = []
        if self._cached_model_type == "qwen3_moe" and self.training and torch.is_grad_enabled():
            def capture(module, inputs, output):
                if torch.is_grad_enabled():
                    records.append(output[0] if isinstance(output, tuple) else output)
            for layer in self.decoder_layers:
                gate = getattr(layer.mlp, "gate", None)
                if gate is not None:
                    handles.append(gate.register_forward_hook(capture))
        try:
            yield records
        finally:
            for handle in handles:
                handle.remove()

    def _router_auxiliary(self, records, valid):
        if not records:
            return None, None
        # Same global expert-load statistic as native Qwen, but sufficient
        # counts replace a [all layers,tokens,topK,experts] one-hot allocation.
        experts = self.config.num_experts
        top_k = self.config.num_experts_per_tok
        valid = valid.reshape(-1)
        sums, counts, total = None, None, 0
        for logits in records:
            if logits.shape != (valid.numel(), experts):
                raise RuntimeError("Router capture shape differs from aligned full-sequence training")
            probs = torch.softmax(logits[valid].float(), dim=-1)
            n = probs.shape[0]
            if n == 0:
                continue
            indices = probs.detach().topk(top_k, dim=-1).indices
            local_count = torch.bincount(indices.reshape(-1), minlength=experts).to(probs.dtype)
            local_sum = probs.sum(dim=0)
            sums = local_sum if sums is None else sums + local_sum
            counts = local_count if counts is None else counts + local_count
            total += n
        if total == 0:
            return records[0].sum() * 0, {"router_applications": len(records), "routed_rows": 0}
        raw_loss = experts * ((counts / total) * (sums / total)).sum()
        coef = float(getattr(self.config, "router_aux_loss_coef", .001))
        return raw_loss * coef, {"router_applications": len(records), "routed_rows": total,
                                 "coefficient": coef, "normalization": "global_executed_nonpadding_layer_token_rows"}

    def forward_hidden(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        with self._router_records() as records:
            out = self._forward_hidden_impl(input_ids, attention_mask, position_ids, **kwargs)
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        out.auxiliary_loss, out.router_statistics = self._router_auxiliary(records, valid)
        return out

    def _forward_hidden_impl(self, input_ids, attention_mask=None, position_ids=None, *,
                       mode="off", need_shallow=False, use_cache=False,
                       replay_depths=None, **kwargs):
        if mode not in ("off", "deep", "adaptive", "replay"):
            raise ValueError(f"Unknown loop mode {mode!r}")
        if use_cache or kwargs.get("past_key_values") is not None:
            raise NotImplementedError("Use the separate cached reference; this API is full-sequence only")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != input_ids.shape:
            raise ValueError("attention_mask must be a two-dimensional padding mask")
        if mode == "off":
            # Exact native depth-one hidden path, including its mask/position
            # conventions. No continue head and no custom decoder loop executes.
            native_kw = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            if position_ids is not None:
                native_kw["position_ids"] = position_ids
            out = self.base_model.model(**native_kw)
            depth = valid.to(torch.int16)
            return HiddenOutput(out.last_hidden_state, None, None, depth, depth)
        if mode in ("adaptive", "replay") and self.training:
            raise RuntimeError("Adaptive/replay compaction is inference-only; train with aligned off/deep modes")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        if position_ids.shape[0] == 1:
            position_ids = position_ids.expand(input_ids.shape[0], -1)
        if position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must broadcast to [batch, sequence]")
        x = self.base_model.model.embed_tokens(input_ids)
        layout = self._layout(x, attention_mask, position_ids)
        a, b, n = self.loop_config.band_start, self.loop_config.band_end, len(self.decoder_layers)
        first_band = self._layers(x, 0, b, layout)
        halt_logits = self._continue_logits(first_band)
        if mode == "deep":
            chosen = valid
            mixed = self._layers(first_band, a, b, layout)
        else:
            if mode == "replay":
                if replay_depths is None or replay_depths.shape != input_ids.shape:
                    raise ValueError("Replay requires an exact [batch, sequence] depth tensor")
                if replay_depths.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                    raise TypeError("Replay depths must use an integer dtype")
                if torch.any(valid & ~((replay_depths == 1) | (replay_depths == 2))):
                    raise ValueError("Every nonpadding replay depth must be one or two")
                chosen = (replay_depths == 2) & valid
            else:
                chosen = (halt_logits >= self.loop_config.threshold) & valid
            mixed = self._selected_second_pass(first_band, chosen, position_ids)
        hidden = self.base_model.model.norm(self._layers(mixed, b, n, layout))
        shallow = None
        if need_shallow:
            with torch.no_grad():
                shallow = self.base_model.model.norm(self._layers(first_band.detach(), b, n, layout)).detach()
        depth = (valid.to(torch.int16) + chosen.to(torch.int16))
        return HiddenOutput(hidden, shallow, halt_logits, depth, depth)

    def forward(self, *args, **kwargs):
        return self.forward_hidden(*args, **kwargs)

    def declaration(self, base_name):
        n, a, b = len(self.decoder_layers), self.loop_config.band_start, self.loop_config.band_end
        deep = {"prefix": [0, b], "loop": [a, b]}
        if b < n:
            deep["suffix"] = [b, n]
        return {"schema": "looped_qwen_base.arch/v1", "base": base_name,
                "depths": {"1": {"prefix": [0, n]},
                           "2": deep},
                "extra_modules": [{"name": "continue_head", "matmul_params": self.config.hidden_size,
                                   "per": "token", "depths": [1, 2],
                                   "notes": "Adaptive policy head; forced-native mode bypasses it."}],
                "notes": "Original shared-band sparse-subsequence repeat; second-pass context is selected-token subset, conservatively charged at context multiplier one. Depths index the input positions producing logits."}

    def save_loop_metadata(self, directory, base_name):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "LOOP_CONFIG.json").write_text(json.dumps(asdict(self.loop_config), indent=2) + "\n")
        (out / "DECLARED_STRUCTURE.json").write_text(json.dumps(self.declaration(base_name), indent=2) + "\n")
        (out / "PARAMETER_REPORT.json").write_text(json.dumps(self.parameter_report(enforce=True), indent=2) + "\n")
