# SPDX-License-Identifier: Apache-2.0
"""Draw a speculative path after the native MTP forward pass."""
import torch
from torch.nn import functional as F

from vllm.triton_utils import tl, triton

_EPS = 1e-6
_CHUNK = 2048


@triton.jit
def _shortlist_ids(latest, inverse, out, unknown: tl.constexpr, vocab: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(latest + row)
    valid = (token >= 0) & (token < vocab)
    local = tl.load(inverse + token, valid, other=-1)
    tl.store(out + row, tl.where(local >= 0, local, unknown))


@triton.jit
def _rms_norm(x, weight, out, width: tl.constexpr, eps: tl.constexpr,
              WEIGHTED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < width
    v = tl.load(x + row * width + i, mask, other=0.).to(tl.float32)
    v = v * tl.rsqrt(tl.sum(v * v, 0) / width + eps)
    if WEIGHTED:
        v = v * tl.load(weight + i, mask, other=0.).to(tl.float32)
    tl.store(out + row * width + i, v.to(out.dtype.element_ty), mask)


@triton.jit
def _step_input(state, weight, token, context, gate, bias, out,
                width: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < width
    v = tl.load(state + row * width + i, mask, other=0.).to(tl.float32)
    v = v * tl.rsqrt(tl.sum(v * v, 0) / width + eps)
    v = v * tl.load(weight + i, mask, other=0.).to(tl.float32)
    v += tl.load(token + row * width + i, mask, other=0.).to(tl.float32)
    v += (tl.load(gate + i, mask, other=0.).to(tl.float32)
          * tl.load(context + row * width + i, mask, other=0.).to(tl.float32))
    v += tl.load(bias + i, mask, other=0.).to(tl.float32)
    tl.store(out + row * width + i, v.to(out.dtype.element_ty), mask)


@triton.jit
def _gated(gate_up, out, expansion: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < expansion
    line = gate_up + row * 2 * expansion
    gate = tl.load(line + i, mask, other=0.).to(tl.float32)
    up = tl.load(line + expansion + i, mask, other=0.).to(tl.float32)
    tl.store(out + row * expansion + i,
             (gate * tl.sigmoid(gate) * up).to(out.dtype.element_ty), mask)


@triton.jit
def _draw(logits, noise, probs, vocab_ids, local_out, tokens, step,
          size: tl.constexpr, depth: tl.constexpr, BLOCK: tl.constexpr):
    """Store softmax(logits) and draw from exactly the stored values."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    line = logits + row * size
    top = -float("inf")
    for start in tl.static_range(0, size, BLOCK):
        x = tl.load(line + start + i, start + i < size, other=0.).to(tl.float32)
        top = tl.maximum(top, tl.max(tl.where(start + i < size, x, -float("inf")), 0))
    total = 0.
    for start in tl.static_range(0, size, BLOCK):
        x = tl.load(line + start + i, start + i < size, other=0.).to(tl.float32)
        total += tl.sum(tl.where(start + i < size, tl.exp(x - top), 0.), 0)
    best = -1.
    choice = 0
    for start in tl.static_range(0, size, BLOCK):
        mask = start + i < size
        x = tl.load(line + start + i, mask, other=0.).to(tl.float32)
        q = tl.exp(x - top) / total
        tl.store(probs + row * size + start + i, q, mask)
        waiting = tl.load(noise + row * size + start + i, mask, other=1.)
        score, index = tl.max(tl.where(mask, q / waiting, -1.), 0, return_indices=True)
        choice = tl.where(score > best, start + index, choice)
        best = tl.maximum(best, score)
    tl.store(local_out + row, choice)
    tl.store(tokens + row * depth + step, tl.load(vocab_ids + choice))


class ContinuationSampler:
    def __init__(self, draft, proposals, use_cudagraphs):
        self.model = draft
        self.student = draft.student
        self.proposals = proposals
        self.depth, self.max_batch, _ = proposals.probs.shape
        self.use_cudagraphs = use_cudagraphs
        self.graphs = {}
        self.pool = None

    def _run(self, target, mtp, latest, stochastic):
        # Discarded prefill rows can have a placeholder latest token. Give
        # them, and valid out-of-shortlist tokens, the learned unknown input.
        inverse = self.proposals.inverse_vocab
        index = latest.long().clamp(0, inverse.numel() - 1)
        local = inverse[index]
        local = torch.where(
            (latest >= 0) & (latest < inverse.numel()) & (local >= 0),
            local, self.student.embed.num_embeddings - 1,
        )
        context = self.student.initial(target, mtp, local)
        state = context
        logits = self.model.compute_logits(mtp)
        tokens = []
        for step in range(self.depth):
            if stochastic:
                q = self.proposals.probs[step, : target.shape[0]]
                torch.softmax(logits, -1, out=q)
                local = (q / torch.empty_like(q).exponential_()).argmax(-1)
            else:
                local = logits.argmax(-1)
            tokens.append(self.model.draft_vocab_ids[local])
            if step + 1 < self.depth:
                state = self.student.step(state, context, local, step)
                logits = self.student.logits(state)
        return torch.stack(tokens, dim=1)

    def _run_fused(self, target, mtp, latest):
        """The stochastic path of _run with its small operations fused.

        The verifier needs proposals.probs to hold the distribution each
        token was drawn from; _draw writes it and races over the same values.
        """
        student = self.student
        probs = self.proposals.probs
        inverse = self.proposals.inverse_vocab
        vocab_ids = self.model.draft_vocab_ids
        rows, hidden = target.shape
        size = probs.shape[2]
        width = student.norm.weight.shape[0]
        block = triton.next_power_of_2(width)
        grid = (rows,)

        def norm(x, weight):
            out = torch.empty_like(x)
            _rms_norm[grid](x, weight, out, width, _EPS, True, block)
            return out

        noise = torch.empty(
            (self.depth, rows, size), dtype=torch.float32, device=target.device
        ).exponential_()
        tokens = torch.empty((rows, self.depth), dtype=vocab_ids.dtype, device=target.device)
        local = torch.empty((rows,), dtype=torch.long, device=target.device)
        _shortlist_ids[grid](latest, inverse, local, student.embed.num_embeddings - 1,
                             inverse.numel())

        wide = triton.next_power_of_2(hidden)
        unit_target = torch.empty_like(target)
        unit_mtp = torch.empty_like(mtp)
        _rms_norm[grid](target, target, unit_target, hidden, _EPS, False, wide)
        _rms_norm[grid](mtp, mtp, unit_mtp, hidden, _EPS, False, wide)
        context = F.linear(unit_target, student.h0.weight)
        context.addmm_(unit_mtp, student.z0.weight.t())
        context.addmm_(student.embed(local), student.input_proj.weight.t())
        context = norm(context, student.context_norm.weight)

        state = context
        logits = F.linear(mtp, self.model.draft_head.weight)
        chunk = min(_CHUNK, triton.next_power_of_2(size))
        for step in range(self.depth):
            _draw[grid](logits, noise[step], probs[step], vocab_ids, local, tokens, step,
                        size, self.depth, chunk, num_warps=16)
            if step + 1 == self.depth:
                break
            token = F.linear(student.embed(local), student.token_proj.weight)
            entered = torch.empty_like(context)
            _step_input[grid](state, student.norm.weight, token, context,
                              student.context_gate[step], student.step_embed[step],
                              entered, width, _EPS, block)
            state = entered
            for layer in student.blocks:
                gate_up = F.linear(norm(state, layer.norm.weight), layer.gate_up.weight)
                expansion = gate_up.shape[1] // 2
                gated = gate_up.new_empty((rows, expansion))
                _gated[grid](gate_up, gated, expansion, triton.next_power_of_2(expansion))
                state.addmm_(gated, layer.down.weight.t())
            logits = F.linear(norm(state, student.out_norm.weight), student.head.weight)
        return tokens

    def __call__(self, target, mtp, latest):
        stochastic = self.proposals.stochastic
        if not self.use_cudagraphs or not stochastic:
            return self._run(target, mtp, latest, stochastic)

        count = target.shape[0]
        size = min(self.max_batch, 1 << (count - 1).bit_length())
        if size not in self.graphs:
            target_buf = target.new_zeros((size, target.shape[-1]))
            mtp_buf = mtp.new_zeros((size, mtp.shape[-1]))
            latest_buf = latest.new_zeros((size,))
            self._run_fused(target_buf, mtp_buf, latest_buf)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                tokens = self._run_fused(target_buf, mtp_buf, latest_buf)
            self.pool = graph.pool()
            self.graphs[size] = (target_buf, mtp_buf, latest_buf, tokens, graph)

        target_buf, mtp_buf, latest_buf, tokens, graph = self.graphs[size]
        target_buf[:count].copy_(target)
        mtp_buf[:count].copy_(mtp)
        latest_buf[:count].copy_(latest)
        graph.replay()
        # The scheduler and its D2H stream can retain the result past replay.
        return tokens[:count].clone()
