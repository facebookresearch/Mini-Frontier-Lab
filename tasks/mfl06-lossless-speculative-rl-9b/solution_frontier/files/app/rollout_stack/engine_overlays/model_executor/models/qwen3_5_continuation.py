# SPDX-License-Identifier: Apache-2.0
"""Predict later draft tokens from the preceding MTP and target hidden states."""
import torch
from torch import nn
from torch.nn import functional as F


class GatedBlock(nn.Module):
    def __init__(self, width: int, expansion: int):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gate_up = nn.Linear(width, 2 * expansion, bias=False)
        self.down = nn.Linear(expansion, width, bias=False)

    def forward(self, state):
        gate, up = self.gate_up(self.norm(state)).chunk(2, dim=-1)
        return state + self.down(F.silu(gate) * up)


class MTPContinuation(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.mtp_continuation_width
        embed_dim = config.mtp_continuation_embedding
        vocab = config.mtp_draft_vocab_size
        self.h0 = nn.Linear(config.hidden_size, width, bias=False)
        self.z0 = nn.Linear(config.hidden_size, width, bias=False)
        self.embed = nn.Embedding(vocab + 1, embed_dim)
        self.input_proj = nn.Linear(embed_dim, width, bias=False)
        self.token_proj = nn.Linear(embed_dim, width, bias=False)
        self.context_norm = nn.RMSNorm(width, eps=1e-6)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.context_gate = nn.Parameter(torch.empty(8, width))
        self.step_embed = nn.Parameter(torch.empty(8, width))
        self.blocks = nn.ModuleList(
            GatedBlock(width, config.mtp_continuation_expansion)
            for _ in range(config.mtp_continuation_blocks)
        )
        self.out_norm = nn.RMSNorm(width, eps=1e-6)
        self.head = nn.Linear(width, vocab, bias=False)

    def initial(self, target, mtp, latest_token):
        context = self.h0(F.rms_norm(target, (target.shape[-1],), eps=1e-6))
        context = context + self.z0(F.rms_norm(mtp, (mtp.shape[-1],), eps=1e-6))
        context = context + self.input_proj(self.embed(latest_token))
        return self.context_norm(context)

    def step(self, state, context, token, depth):
        state = (
            self.norm(state) + self.token_proj(self.embed(token))
            + self.context_gate[depth] * context + self.step_embed[depth]
        )
        for block in self.blocks:
            state = block(state)
        return state

    def logits(self, state):
        return self.head(self.out_norm(state)).float()
