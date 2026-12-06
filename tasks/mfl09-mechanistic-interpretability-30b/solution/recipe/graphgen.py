"""Lean batched sampler for Muse with a static KV cache, equivalent to harness.generate (HF generate with
temperature 1.0, top-k 64, top-p 0.95, left padding, steering added in fp32 at every non-pad non-BOS prompt position
and at every generated position)."""
import math
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, "/app")
from steering import harness  # noqa: E402

BOS, PAD, EOS = harness.BOS, harness.PAD, harness.EOS


class FastMuse:
    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self.cfg = self.lm.config
        self.layers = self.lm.layers
        self.n = self.cfg.num_hidden_layers
        self.local = [t == "sliding_attention" for t in self.cfg.layer_types]
        self.rope_on = [bool(t) for t in self.cfg.layer_rope_theta]
        self.window = self.cfg.sliding_window
        self.mult = self.cfg.output_multiplier
        self.cap = self.cfg.final_logit_softcapping
        self.nh = self.cfg.num_attention_heads
        self.nkv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim

    def logits(self, h):
        z = self.model.lm_head(self.lm.norm(h))
        z = z * self.mult
        z = z / self.cap
        z = torch.tanh(z)
        z = z * self.cap
        return z

    def layer(self, i, h, cos, sin, kc, vc, t0, t1, mask, vec, vmask):
        """h [B, S, D] for cache slots t0..t1-1; mask bool [B, 1, S, t1] (True = attend)."""
        lay = self.layers[i]
        att = lay.self_attn
        B, S, D = h.shape
        res = h
        x = lay.input_layernorm(h)
        q = att.q_proj(x).view(B, S, self.nh, self.hd).transpose(1, 2)
        k = att.k_proj(x).view(B, S, self.nkv, self.hd).transpose(1, 2)
        v = att.v_proj(x).view(B, S, self.nkv, self.hd).transpose(1, 2)
        q = att.qk_norm(q) * att.qk_scale_factor
        k = att.qk_norm(k)
        if self.rope_on[i]:
            q, k = harness_rope(q, k, cos, sin)
        kc[i][:, :, t0:t1] = k
        vc[i][:, :, t0:t1] = v
        K = kc[i][:, :, :t1]
        V = vc[i][:, :, :t1]
        if S > 1:
            rep = self.nh // self.nkv
            Ke = K[:, :, None].expand(B, self.nkv, rep, t1, self.hd).reshape(B, self.nh, t1, self.hd)
            Ve = V[:, :, None].expand(B, self.nkv, rep, t1, self.hd).reshape(B, self.nh, t1, self.hd)
            o = F.scaled_dot_product_attention(q, Ke, Ve, attn_mask=mask, scale=att.scaling)
            o = o.transpose(1, 2).reshape(B, S, -1)
        else:
            # decode: grouped-query attention without materialising repeated K/V
            rep = self.nh // self.nkv
            qg = q.view(B, self.nkv, rep, self.hd)                      # [B, g, r, d]
            sc = torch.matmul(qg, K.transpose(-1, -2)).float() * att.scaling   # [B, g, r, T]
            sc = sc.masked_fill(~mask, float("-inf"))                   # mask [B, 1, 1, T]
            pr = torch.softmax(sc, dim=-1).to(V.dtype)
            o = torch.matmul(pr, V)                                     # [B, g, r, d]
            o = o.reshape(B, 1, self.nh * self.hd)
        o = o * torch.sigmoid(att.gate_proj(x))
        o = att.o_proj(o)
        o = lay.post_attention_layernorm(o)
        h = res + o
        res = h
        x = lay.pre_feedforward_layernorm(h)
        x = lay.mlp(x)
        x = lay.post_feedforward_layernorm(x)
        h = res + x
        if vec is not None:
            if vmask is None:
                h = (h.float() + vec).to(h.dtype)
            else:
                h = (h.float() + vmask[..., None] * vec).to(h.dtype)
        return h

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, vecs, max_new, seed=None, gen=None):
        """input_ids/attention_mask: left-padded [B, T0]. vecs: {layer: fp32 tensor}. Returns new ids [B, <=max_new]."""
        dev = input_ids.device
        B, T0 = input_ids.shape
        Tm = T0 + max_new
        dt = self.layers[0].self_attn.q_proj.weight.dtype
        kc = [torch.empty(B, self.nkv, Tm, self.hd, dtype=dt, device=dev) for _ in range(self.n)]
        vc = [torch.empty(B, self.nkv, Tm, self.hd, dtype=dt, device=dev) for _ in range(self.n)]
        am = attention_mask.bool()
        valid = torch.zeros(B, Tm, dtype=torch.bool, device=dev)
        valid[:, :T0] = am
        vecs = {L: v.to(device=dev, dtype=torch.float32) for L, v in vecs.items()}
        # positions as HF generate: cumsum of the attention mask - 1, pads -> 0
        pos = am.long().cumsum(-1) - 1
        pos = pos.masked_fill(~am, 0)
        # ---- prefill
        idx = torch.arange(T0, device=dev)
        causal = idx[None, :] <= idx[:, None]                       # [T0(q), T0(k)]
        win = idx[None, :] > idx[:, None] - self.window
        diag = torch.eye(T0, dtype=torch.bool, device=dev)
        base = causal[None] & am[:, None, :]                        # [B, q, k]
        base = base | diag[None]                                    # pad rows attend to themselves (finite garbage)
        m_full = base[:, None]
        m_loc = (base & (win[None] | diag[None]))[:, None]
        vmask = (am & (input_ids != BOS)).float()
        h = self.lm.embed_tokens(input_ids)
        cos, sin = self.lm.rotary_emb(h, pos)
        for i in range(self.n):
            h = self.layer(i, h, cos, sin, kc, vc, 0, T0, m_loc if self.local[i] else m_full,
                           vecs.get(i), vmask)
        logits = self.logits(h[:, -1:]).float()[:, 0]
        out = torch.full((B, max_new), PAD, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        eos = torch.as_tensor(EOS, device=dev)
        cur_pos = pos[:, -1:]
        for s in range(max_new):
            tok = sample(logits, gen)
            tok = torch.where(done, torch.full_like(tok, PAD), tok)
            out[:, s] = tok
            done = done | torch.isin(tok, eos)
            if s == max_new - 1:
                break
            if s % 16 == 15 and bool(done.all()):
                break
            t = T0 + s
            valid[:, t] = True
            cur_pos = cur_pos + 1
            h = self.lm.embed_tokens(tok[:, None])
            cos, sin = self.lm.rotary_emb(h, cur_pos)
            kidx = torch.arange(t + 1, device=dev)
            mf = valid[:, None, None, :t + 1]
            ml = mf & (kidx > t - self.window)[None, None, None, :]
            for i in range(self.n):
                h = self.layer(i, h, cos, sin, kc, vc, t, t + 1, ml if self.local[i] else mf, vecs.get(i), None)
            logits = self.logits(h).float()[:, 0]
        # trim
        n_used = int((out != PAD).any(0).nonzero().max()) + 1 if (out != PAD).any() else 0
        return out[:, :max(n_used, 1)]


def harness_rope(q, k, cos, sin):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import apply_rotary_pos_emb
    return apply_rotary_pos_emb(q, k, cos, sin)


def sample(logits, gen=None, top_k=64, top_p=0.95):
    """HF order: top-k then top-p (on the top-k renormalised distribution), multinomial."""
    vals, idx = torch.topk(logits, top_k, dim=-1)                 # descending
    probs = torch.softmax(vals, dim=-1)
    # HF: sort ascending, remove tokens with cumulative prob <= 1 - top_p (keep at least the last one)
    asc = probs.flip(-1)
    cum = asc.cumsum(-1)
    remove = cum <= (1 - top_p)
    remove[:, -1] = False
    asc = asc.masked_fill(remove, 0.0)
    p = asc.flip(-1)
    p = p / p.sum(-1, keepdim=True)
    choice = torch.multinomial(p, 1, generator=gen)
    return idx.gather(-1, choice)[:, 0]


@torch.no_grad()
def fast_generate(fm, tok, texts, vecs, max_new, seed, batch):
    """Drop-in for harness.generate returning (text, ids) per prompt."""
    outs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(fm.model.device)
        g = torch.Generator(device=fm.model.device)
        g.manual_seed(seed * 100003 + i)
        new = fm.generate(enc.input_ids, enc.attention_mask, vecs, max_new, gen=g)
        for j in range(new.shape[0]):
            ids = new[j].tolist()
            while ids and ids[-1] == PAD:
                ids.pop()
            text = tok.decode(ids, skip_special_tokens=False).replace("<|finetune_right_pad|>", "")
            outs.append((text, ids))
    return outs


class GraphMuse(FastMuse):
    """FastMuse with the decode step captured in a CUDA graph (static KV cache of length Tm, full-length masked
    attention)."""

    def layer_decode(self, i, h, cos, sin, kc, vc, t_buf, mask, vec):
        lay = self.layers[i]
        att = lay.self_attn
        B = h.shape[0]
        res = h
        x = lay.input_layernorm(h)
        q = att.q_proj(x).view(B, 1, self.nh, self.hd).transpose(1, 2)
        k = att.k_proj(x).view(B, 1, self.nkv, self.hd).transpose(1, 2)
        v = att.v_proj(x).view(B, 1, self.nkv, self.hd).transpose(1, 2)
        q = att.qk_norm(q) * att.qk_scale_factor
        k = att.qk_norm(k)
        if self.rope_on[i]:
            q, k = harness_rope(q, k, cos, sin)
        kc[i].index_copy_(2, t_buf, k)
        vc[i].index_copy_(2, t_buf, v)
        rep = self.nh // self.nkv
        qg = q.view(B, self.nkv, rep, self.hd)
        sc = torch.matmul(qg, kc[i].transpose(-1, -2)).float() * att.scaling
        sc = sc.masked_fill(~mask, float("-inf"))
        pr = torch.softmax(sc, dim=-1).to(vc[i].dtype)
        o = torch.matmul(pr, vc[i]).reshape(B, 1, self.nh * self.hd)
        o = o * torch.sigmoid(att.gate_proj(x))
        o = att.o_proj(o)
        o = lay.post_attention_layernorm(o)
        h = res + o
        res = h
        x = lay.pre_feedforward_layernorm(h)
        x = lay.mlp(x)
        x = lay.post_feedforward_layernorm(x)
        h = res + x
        if vec is not None:
            h = (h.float() + vec).to(h.dtype)
        return h

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, vecs, max_new, seed=None, gen=None, prefill_chunk=32,
                 forced=None, return_logits=False, keep_from=0):
        dev = input_ids.device
        B, T0 = input_ids.shape
        Tm = T0 + max_new
        dt = self.layers[0].self_attn.q_proj.weight.dtype
        kc = [torch.zeros(B, self.nkv, Tm, self.hd, dtype=dt, device=dev) for _ in range(self.n)]
        vc = [torch.zeros(B, self.nkv, Tm, self.hd, dtype=dt, device=dev) for _ in range(self.n)]
        am = attention_mask.bool()
        valid = torch.zeros(B, Tm, dtype=torch.bool, device=dev)
        valid[:, :T0] = am
        vecs = {L: v.to(device=dev, dtype=torch.float32).contiguous() for L, v in vecs.items()}
        pos = (am.long().cumsum(-1) - 1).masked_fill(~am, 0)
        # ---- prefill in sub-batches
        idx = torch.arange(T0, device=dev)
        causal = idx[None, :] <= idx[:, None]
        win = idx[None, :] > idx[:, None] - self.window
        diag = torch.eye(T0, dtype=torch.bool, device=dev)
        last_logits = []
        for b0 in range(0, B, prefill_chunk):
            b1 = min(B, b0 + prefill_chunk)
            ids = input_ids[b0:b1]
            a = am[b0:b1]
            base = (causal[None] & a[:, None, :]) | diag[None]
            m_full = base[:, None]
            m_loc = (base & (win[None] | diag[None]))[:, None]
            vmask = (a & (ids != BOS)).float()
            h = self.lm.embed_tokens(ids)
            cos, sin = self.lm.rotary_emb(h, pos[b0:b1])
            kv = [x[b0:b1] for x in kc]
            vv = [x[b0:b1] for x in vc]
            for i in range(self.n):
                h = self.layer(i, h, cos, sin, kv, vv, 0, T0, m_loc if self.local[i] else m_full, vecs.get(i), vmask)
            last_logits.append(self.logits(h[:, -1:]).float()[:, 0])
            del h, base, m_full, m_loc, kv, vv
        logits = torch.cat(last_logits)
        # ---- static decode buffers + graph
        tok_buf = torch.zeros(B, dtype=torch.long, device=dev)
        pos_buf = pos[:, -1:].clone()
        t_buf = torch.zeros(1, dtype=torch.long, device=dev)
        kidx = torch.arange(Tm, device=dev)
        logit_buf = torch.zeros(B, logits.shape[-1], dtype=torch.float32, device=dev)

        def step():
            h = self.lm.embed_tokens(tok_buf[:, None])
            cos, sin = self.lm.rotary_emb(h, pos_buf)
            mf = valid[:, None, None, :]
            ml = mf & (kidx > t_buf - self.window)[None, None, None, :]
            for i in range(self.n):
                h = self.layer_decode(i, h, cos, sin, kc, vc, t_buf, ml if self.local[i] else mf, vecs.get(i))
            logit_buf.copy_(self.logits(h).float()[:, 0])

        # warm up on a side stream, then capture
        t_buf.fill_(T0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            step()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        out = torch.full((B, max_new), PAD, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        eos = torch.as_tensor(EOS, device=dev)
        all_logits = [logits] if (return_logits and keep_from == 0) else []
        for s_ in range(max_new):
            if forced is not None:
                tok = forced[:, s_] if s_ < forced.shape[1] else sample(logits, gen)
            else:
                tok = sample(logits, gen)
            tok = torch.where(done, torch.full_like(tok, PAD), tok)
            out[:, s_] = tok
            if forced is None:
                done = done | torch.isin(tok, eos)
            if s_ == max_new - 1:
                break
            if forced is None and s_ % 16 == 15 and bool(done.all()):
                break
            if forced is not None and s_ >= forced.shape[1]:
                break
            t = T0 + s_
            valid[:, t] = True
            pos_buf += 1
            t_buf.fill_(t)
            tok_buf.copy_(tok)
            graph.replay()
            logits = logit_buf.clone()
            if return_logits and s_ + 1 >= keep_from:
                all_logits.append(logits)
        del graph
        if return_logits:
            return out, torch.stack(all_logits, 1)
        n_used = int((out != PAD).any(0).nonzero().max()) + 1 if (out != PAD).any() else 1
        return out[:, :n_used]
