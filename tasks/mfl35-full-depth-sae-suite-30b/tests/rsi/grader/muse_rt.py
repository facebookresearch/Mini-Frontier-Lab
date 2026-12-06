"""Muse-Glimmer-30B runtime owned by the grader.

Runs the text decoder layer by layer so that a clean pass can cache the residual stream at every graded site and a
spliced pass can restart from layer n+1. The logit path is the official one from
`MuseGlimmerForConditionalGeneration.forward` (transformers 5.19.0, lines 1176-1181):

    logits = lm_head(norm(h)); logits = logits * output_multiplier; logits = logits / cap; tanh; * cap

applied in the same order and dtype, so `logits()` is bit-identical to the official forward (checked in step 0).

Site convention: site n is the output of `model.language_model.layers[n]` (residual stream after block n, before the
final norm). The `hidden_states` tuple is never used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

NUM_LAYERS = 52
D_MODEL = 6656


def load_muse(path: str, device: str | torch.device, dtype=torch.bfloat16, attn: str = "sdpa"):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        path, dtype=dtype, device_map={"": str(device)}, attn_implementation=attn)
    model.eval().requires_grad_(False)
    return model


@dataclass
class Context:
    """Per-batch tensors shared by every pass over the same input ids."""
    h0: torch.Tensor
    position_ids: torch.Tensor
    mask_map: dict
    position_embeddings: tuple


class MuseRunner:
    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model          # MuseGlimmerTextModel
        self.cfg = self.lm.config                     # MuseGlimmerTextConfig
        self.embed = model.model.get_input_embeddings()
        self.head = model.lm_head
        self.layer_types = list(self.cfg.layer_types)
        self.rope_on = [bool(t) for t in self.cfg.layer_rope_theta]
        self.n_layers = self.cfg.num_hidden_layers
        self.mult = self.cfg.output_multiplier
        self.cap = self.cfg.final_logit_softcapping

    @torch.no_grad()
    def prepare(self, input_ids: torch.Tensor) -> Context:
        """Embeddings, positions, masks and rotary tables, exactly as MuseGlimmerTextModel.forward builds them
        (no cache, no padding mask: batches are right-padded and pad positions are ignored downstream)."""
        h0 = self.embed(input_ids)
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        kw = {"config": self.cfg, "inputs_embeds": h0, "attention_mask": None, "past_key_values": None,
              "position_ids": position_ids}
        mask_map = {"full_attention": create_causal_mask(**kw),
                    "sliding_attention": create_sliding_window_causal_mask(**kw)}
        pe = self.lm.rotary_emb(h0, position_ids)
        return Context(h0, position_ids, mask_map, pe)

    @torch.no_grad()
    def run_layers(self, h: torch.Tensor, ctx: Context, start: int, end: int,
                   capture: set[int] | None = None) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Apply layers start..end-1 to h; return the final h and the outputs of layers in `capture`."""
        caps = {}
        for i in range(start, end):
            h = self.lm.layers[i](
                h,
                attention_mask=ctx.mask_map[self.layer_types[i]],
                position_embeddings=ctx.position_embeddings if self.rope_on[i] else None,
                position_ids=ctx.position_ids,
                past_key_values=None,
            )
            if capture is not None and i in capture:
                caps[i] = h
        return h, caps

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Official logit path, same op order and dtype as MuseGlimmerForConditionalGeneration.forward."""
        z = self.head(self.lm.norm(h))
        z = z * self.mult
        z = z / self.cap
        z = torch.tanh(z)
        z = z * self.cap
        return z

    @torch.no_grad()
    def clean(self, input_ids: torch.Tensor, sites: set[int]):
        """One clean pass: context, residuals at `sites`, final hidden state."""
        ctx = self.prepare(input_ids)
        h, caps = self.run_layers(ctx.h0, ctx, 0, self.n_layers, capture=sites)
        return ctx, caps, h

    @torch.no_grad()
    def from_site(self, x_site: torch.Tensor, ctx: Context, site: int) -> torch.Tensor:
        """Logits after replacing the output of layer `site` with x_site."""
        h, _ = self.run_layers(x_site, ctx, site + 1, self.n_layers)
        return self.logits(h)


def kl_rows(clean_logits: torch.Tensor, other_logits: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """KL(p_clean || p_other) per position in fp32, chunked over positions. Inputs (T, V); returns (T,) fp32."""
    out = torch.empty(clean_logits.shape[0], dtype=torch.float32, device=clean_logits.device)
    for s in range(0, clean_logits.shape[0], chunk):
        lp = torch.log_softmax(clean_logits[s:s + chunk].float(), dim=-1)
        lq = torch.log_softmax(other_logits[s:s + chunk].float(), dim=-1)
        out[s:s + chunk] = (lp.exp() * (lp - lq)).sum(-1)
    return out


def ce_rows(logits: torch.Tensor, targets: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Next-token cross-entropy per position in fp32. logits (T, V) predict targets (T,)."""
    out = torch.empty(logits.shape[0], dtype=torch.float32, device=logits.device)
    for s in range(0, logits.shape[0], chunk):
        lq = torch.log_softmax(logits[s:s + chunk].float(), dim=-1)
        out[s:s + chunk] = -lq.gather(-1, targets[s:s + chunk, None]).squeeze(-1)
    return out
