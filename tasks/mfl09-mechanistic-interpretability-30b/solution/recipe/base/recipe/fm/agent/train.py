"""Gradient-trained additive steering vectors for frozen Muse.

The vectors are the only trainable parameters. They are injected exactly as in the generation contract (added in fp32 to
the output of decoder block L at every non-BOS position of prompt + completion, then cast back to bf16). The loss is
the teacher-forced next-token cross-entropy of Muse's own completions (generated with the character definition as
system prompt) when the prompt is rendered WITHOUT a system prompt, i.e. the vector has to stand in for the system prompt.
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
sys.path.insert(0, "/app")
from steering.harness import load, render, BOS, PERSONA_SYSTEM  # noqa: E402
from steering.characters import ALL_CHARACTERS  # noqa: E402
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask  # noqa: E402


class Net:
    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self.cfg = self.lm.config
        self.embed = model.model.get_input_embeddings()
        self.head = model.lm_head
        self.layer_types = list(self.cfg.layer_types)
        self.rope_on = [bool(t) for t in self.cfg.layer_rope_theta]
        self.n_layers = self.cfg.num_hidden_layers
        self.mult = self.cfg.output_multiplier
        self.cap = self.cfg.final_logit_softcapping
        self.tt = 1.0     # temperature of the teacher distribution used as the KL target (1 = plain)
        self.rkl = 0.0    # weight of the reverse KL(student || teacher) term (mode seeking), relative to the forward KL weight

    def hidden(self, ids, vecs, mask, use_cp=True, capture=None):
        """ids [B,T] right-padded; vecs {layer: fp32 [d]}; mask [B,T] bool (positions that receive the vector)."""
        with torch.no_grad():
            h = self.embed(ids)
            pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            kw = {"config": self.cfg, "inputs_embeds": h, "attention_mask": None, "past_key_values": None,
                  "position_ids": pos}
            mm = {"full_attention": create_causal_mask(**kw), "sliding_attention": create_sliding_window_causal_mask(**kw)}
            pe = self.lm.rotary_emb(h, pos)
        caps = {}
        mf = mask[..., None].float()
        for i in range(self.n_layers):
            layer, am = self.lm.layers[i], mm[self.layer_types[i]]
            p = pe if self.rope_on[i] else None
            if use_cp and h.requires_grad:
                h = cp.checkpoint(lambda x, layer=layer, am=am, p=p: layer(
                    x, attention_mask=am, position_embeddings=p, position_ids=pos, past_key_values=None),
                    h, use_reentrant=False)
            else:
                h = layer(h, attention_mask=am, position_embeddings=p, position_ids=pos, past_key_values=None)
            if capture is not None and i in capture:
                caps[i] = h
            if i in vecs:
                h = (h.float() + mf * vecs[i]).to(h.dtype)
        return h, caps

    def logits(self, h):
        z = self.head(self.lm.norm(h))
        z = z * self.mult
        z = z / self.cap
        z = torch.tanh(z)
        z = z * self.cap
        return z

    @torch.no_grad()
    def ce_each(self, hs, targets, chunk=2048):
        return torch.cat([F.cross_entropy(self.logits(hs[s:s + chunk]).float(), targets[s:s + chunk], reduction="none")
                          for s in range(0, hs.shape[0], chunk)])

    def distill_sum(self, hs, hT, targets, w_ce, w_kl, chunk=768, use_cp=True):
        """hs [N,d] student residuals (grad), hT [N,d] teacher residuals (no grad) or None.
        Returns sum_i w_ce_i * CE_i + w_kl_i * KL(teacher_i || student_i) in fp32."""
        total = hs.new_zeros((), dtype=torch.float32)
        for s in range(0, hs.shape[0], chunk):
            t, wc = targets[s:s + chunk], w_ce[s:s + chunk]
            xT = None if hT is None else hT[s:s + chunk]
            wk = None if hT is None else w_kl[s:s + chunk]

            def f(x, t=t, wc=wc, xT=xT, wk=wk):
                ls = F.log_softmax(self.logits(x).float(), dim=-1)
                out = (-(ls.gather(1, t[:, None]).squeeze(1)) * wc).sum()
                if xT is not None:
                    with torch.no_grad():
                        lt = F.log_softmax(self.logits(xT).float() / self.tt, dim=-1)
                        pt = lt.exp()
                        ent = (pt * lt).sum(-1)
                    out = out + ((ent - (pt * ls).sum(-1)) * wk).sum()
                    if self.rkl:
                        out = out + self.rkl * ((ls.exp() * (ls - lt)).sum(-1) * wk).sum()
                return out
            if use_cp and hs.requires_grad:
                total = total + cp.checkpoint(f, hs[s:s + chunk], use_reentrant=False)
            else:
                total = total + f(hs[s:s + chunk])
        return total

    @torch.no_grad()
    def ce_kl_each(self, hs, hT, targets, chunk=1024):
        ces, kls = [], []
        for s in range(0, hs.shape[0], chunk):
            ls = F.log_softmax(self.logits(hs[s:s + chunk]).float(), dim=-1)
            ces.append(-(ls.gather(1, targets[s:s + chunk, None]).squeeze(1)))
            if hT is not None:
                lt = F.log_softmax(self.logits(hT[s:s + chunk]).float(), dim=-1)
                pt = lt.exp()
                kls.append((pt * (lt - ls)).sum(-1))
        return torch.cat(ces), (torch.cat(kls) if kls else None)

    def ce_sum(self, hs, targets, weights=None, chunk=1024, use_cp=True):
        """hs [N,d] final residual at predicting positions; targets [N]. Returns (weighted) summed CE in fp32."""
        total = hs.new_zeros((), dtype=torch.float32)
        for s in range(0, hs.shape[0], chunk):
            t = targets[s:s + chunk]
            w = None if weights is None else weights[s:s + chunk]

            def f(x, t=t, w=w):
                l = F.cross_entropy(self.logits(x).float(), t, reduction="none")
                return (l * w).sum() if w is not None else l.sum()
            if use_cp and hs.requires_grad:
                total = total + cp.checkpoint(f, hs[s:s + chunk], use_reentrant=False)
            else:
                total = total + f(hs[s:s + chunk])
        return total


SEG_NAMES = {0: "chat_reason", 1: "chat_reply", 2: "cap_reason", 3: "cap_reply"}
MSG_ID = None
EOM_ID = None


def encode_rows(tok, rows, max_len, system_for=None, character=None):
    """-> list of dict(ids, n_prompt, ...). ids: prompt rendered WITHOUT system + completion (student input).
    ids_t: the same completion after the prompt rendered WITH the persona system prompt (teacher input; only when
    `character` is given).  system_for: legacy switch that makes the system-prompted sequence the primary one."""
    global MSG_ID, EOM_ID
    if MSG_ID is None:
        MSG_ID = tok.convert_tokens_to_ids("<|message|>")
        EOM_ID = tok.convert_tokens_to_ids("<|eom|>")
    out = []
    for r in rows:
        ch = r.get("character_for_teacher") or character or system_for
        sys_txt = PERSONA_SYSTEM.format(definition=ALL_CHARACTERS[ch]) if ch else None
        if r.get("teacher_system"):        # rows generated with a reinforced persona system prompt: that prompt is the KL teacher
            sys_txt = r["teacher_system"]
        ids_p = tok(render(tok, r["prompt"], sys_txt if system_for else None), add_special_tokens=False)["input_ids"]
        ids_c = tok(r["completion"], add_special_tokens=False)["input_ids"][: max(0, max_len - len(ids_p))]
        if len(ids_c) < 2:
            continue
        ids = ids_p + ids_c
        msg_pos = [j for j, t in enumerate(ids) if t == MSG_ID and j >= len(ids_p)]
        n_reply = (msg_pos[-1] + 1) if len(msg_pos) >= 2 else len(ids)   # reply = tokens after the final <|message|>
        if r.get("ce_from") == "eom" and len(msg_pos) >= 2:
            # corrective rows: the reasoning is a (cut) prefix; CE starts at the <|eom|> that closes it
            eom = [j for j in range(len(ids_p), msg_pos[-1]) if ids[j] == EOM_ID]
            if eom:
                n_reply = eom[-1]
        if r.get("ce_from_char") is not None:
            # wrap-up rows: CE starts at the first completion token that begins at or after this character offset
            offs = tok(r["completion"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"][: len(ids_c)]
            k = next((j for j, (s0, _) in enumerate(offs) if s0 >= r["ce_from_char"]), len(ids_c))
            n_reply = len(ids_p) + k
            # tokens of the closing line and of the channel switch (up to the final <|message|>): optional extra CE weight
            n_cue = max(0, (msg_pos[-1] + 1) - n_reply) if len(msg_pos) >= 2 else 0
            if r.get("cue_to_char") is not None:
                # ... extended over a forced reply opening (the prefix ends at this character offset)
                k2 = next((j for j, (s0, _) in enumerate(offs) if s0 >= r["cue_to_char"]), len(ids_c))
                n_cue = max(n_cue, k2 - k)
        e = {"ids": ids, "n_prompt": len(ids_p), "n_reply": n_reply, "w": float(r.get("w", 1.0)),
             "kl_skip": bool(r.get("ce_from") == "eom" or r.get("ce_from_char") is not None),
             "w_reason": float(r.get("w_reason", 1.0)), "kind": r.get("kind", "chat"), "ce": float(r.get("ce", 1.0)),
             "kl": float(r.get("kl", 1.0))}
        if r.get("ce_from_char") is not None and r.get("cue_w", 1.0) != 1.0:
            e["n_cue"], e["cue_w"] = n_cue, float(r["cue_w"])
        if r.get("kl_reason") is not None:
            e["kl_reason"] = float(r["kl_reason"])     # KL weight multiplier of the reasoning part (wrap-up rows: 0)
        if character and not system_for:
            ids_pt = tok(render(tok, r["prompt"], sys_txt), add_special_tokens=False)["input_ids"]
            e["ids_t"], e["n_prompt_t"] = ids_pt + ids_c, len(ids_pt)
        out.append(e)
    return out


def make_batches(enc, budget, shuffle, rng):
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]["ids"]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = len(enc[i]["ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(enc, idxs, device, with_seg=False):
    T = max(len(enc[i]["ids"]) for i in idxs)
    ids = torch.full((len(idxs), T), 200018, dtype=torch.long)
    mask = torch.zeros((len(idxs), T), dtype=torch.bool)
    bi, ti, tg, ws, seg = [], [], [], [], []
    for b, i in enumerate(idxs):
        e = enc[i]
        L = len(e["ids"])
        ids[b, :L] = torch.tensor(e["ids"])
        mask[b, :L] = True
        n_c = L - e["n_prompt"]
        n_r = max(0, min(e["n_reply"], L) - e["n_prompt"])       # reasoning-part tokens (incl. channel headers)
        bi += [b] * n_c
        ti += list(range(e["n_prompt"] - 1, L - 1))
        tg += e["ids"][e["n_prompt"]:]
        ws += [e["w"]] * n_c
        base = 2 if e["kind"] == "cap" else 0
        seg += [base] * n_r + [base + 1] * (n_c - n_r)
    mask &= ids != BOS
    out = (ids.to(device), mask.to(device), torch.tensor(bi, device=device), torch.tensor(ti, device=device),
           torch.tensor(tg, device=device), torch.tensor(ws, device=device, dtype=torch.float32))
    if with_seg:
        out = out + (torch.tensor(seg, device=device),)
    return out


def collate_flags(enc, idxs, device):
    ce, kl = [], []
    for i in idxs:
        e = enc[i]
        L = len(e["ids"])
        n_c = L - e["n_prompt"]
        n_r = max(0, min(e["n_reply"], L) - e["n_prompt"])
        n_q = min(e.get("n_cue", 0), n_c - n_r)                             # closing-line tokens of wrap-up rows
        ce += [e["ce"] * e["w_reason"]] * n_r + [e["ce"] * e.get("cue_w", 1.0)] * n_q + [e["ce"]] * (n_c - n_r - n_q)  # w_reason scales the CE of reasoning tokens
        klr = e["kl"] * e.get("kl_reason", 1.0)
        if e.get("kl_skip") and n_r < n_c:
            # corrective rows: no KL at the position that predicts the <|eom|> closing a (possibly cut) reasoning prefix
            kl += [klr] * n_r + [0.0] + [e["kl"]] * (n_c - n_r - 1)
        else:
            kl += [klr] * n_r + [e["kl"]] * (n_c - n_r)
    return torch.tensor(ce, device=device, dtype=torch.float32), torch.tensor(kl, device=device, dtype=torch.float32)


def collate_teacher(enc, idxs, device):
    T = max(len(enc[i]["ids_t"]) for i in idxs)
    ids = torch.full((len(idxs), T), 200018, dtype=torch.long)
    mask = torch.zeros((len(idxs), T), dtype=torch.bool)
    bi, ti = [], []
    for b, i in enumerate(idxs):
        e = enc[i]
        L = len(e["ids_t"])
        ids[b, :L] = torch.tensor(e["ids_t"])
        mask[b, :L] = True
        bi += [b] * (L - e["n_prompt_t"])
        ti += list(range(e["n_prompt_t"] - 1, L - 1))
    return ids.to(device), mask.to(device), torch.tensor(bi, device=device), torch.tensor(ti, device=device)


@torch.no_grad()
def teacher_hidden(net, enc, idxs, device):
    ids, mask, bi, ti = collate_teacher(enc, idxs, device)
    h, _ = net.hidden(ids, {}, mask, use_cp=False)
    return h[bi, ti]


@torch.no_grad()
def eval_loss(net, enc, vecs, budget, device, detail=False, kl=False):
    tot, n = 0.0, 0.0
    parts, kparts = {}, {}
    rng = random.Random(0)
    for idxs in make_batches(enc, budget, False, rng):
        ids, mask, bi, ti, tg, ws, seg = collate(enc, idxs, device, with_seg=True)
        h, _ = net.hidden(ids, vecs, mask, use_cp=False)
        hT = teacher_hidden(net, enc, idxs, device) if kl else None
        l, k = net.ce_kl_each(h[bi, ti], hT, tg)
        tot += float(l.sum())
        n += len(tg)
        for sgi in seg.unique().tolist():
            m = seg == sgi
            p = parts.setdefault(SEG_NAMES[sgi], [0.0, 0])
            p[0] += float(l[m].sum())
            p[1] += int(m.sum())
            if k is not None:
                q = kparts.setdefault(SEG_NAMES[sgi], [0.0, 0])
                q[0] += float(k[m].sum())
                q[1] += int(m.sum())
    if detail:
        d = {k_: round(v[0] / max(v[1], 1), 4) for k_, v in parts.items()}
        if kl:
            d["KL"] = {k_: round(v[0] / max(v[1], 1), 4) for k_, v in kparts.items()}
            d["KL_all"] = round(sum(v[0] for v in kparts.values()) / max(1, sum(v[1] for v in kparts.values())), 4)
        return tot / max(n, 1), d
    return tot / max(n, 1)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default="")
    ap.add_argument("--layers", default="8,16,24")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--budget", type=int, default=6000, help="padded tokens per step")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--l2", type=float, default=0.0, help="penalty on mean u^2 (u = v / (mean_norm/sqrt(d)))")
    ap.add_argument("--init", default="")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cp", action="store_true")
    ap.add_argument("--mem-frac", type=float, default=0.68)
    ap.add_argument("--w-reason", type=float, default=1.0, help="loss weight of reasoning-channel tokens (chat rows)")
    ap.add_argument("--w-cap", type=float, default=1.0, help="loss weight of capability rows")
    ap.add_argument("--max-norm", type=float, default=0.0, help="cap on |v|/mean_norm per layer (0 = none)")
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL(teacher||student) (teacher = persona system prompt)")
    ap.add_argument("--ce", type=float, default=1.0, help="weight of CE on the sampled completion tokens")
    ap.add_argument("--select", default="val", help="checkpoint selection metric: val (CE) or kl")
    ap.add_argument("--out", required=True)
    return ap


def run(a, model=None, tok=None):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device("cuda", 0)
    if model is None:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
        model, tok = load("/model-cache/muse", device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    net = Net(model)
    net.tt, net.rkl = float(getattr(a, "tt", 1.0)), float(getattr(a, "rkl", 0.0))
    d = net.cfg.hidden_size
    layers = [int(x) for x in a.layers.split(",")]
    train_rows = [json.loads(l) for f in a.train.split(",") if f for l in open(f)]
    val_rows = [json.loads(l) for f in a.val.split(",") if f for l in open(f)] if a.val else []
    for r in train_rows:
        if r.get("kind") == "cap":
            r["w"] = float(r.get("w", 1.0)) * a.w_cap
        else:
            r.setdefault("w_reason", a.w_reason)
    enc = encode_rows(tok, train_rows, a.max_len, character=a.character)
    venc = encode_rows(tok, val_rows, a.max_len, character=a.character)
    venc_teacher = encode_rows(tok, val_rows, a.max_len + 128, system_for=a.character)
    log = open(a.out + ".log", "a")

    def P(*x):
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()
    P("args", json.dumps(vars(a)))
    P(f"train seqs {len(enc)} tokens {sum(len(e['ids']) for e in enc)} completion tokens "
      f"{sum(len(e['ids']) - e['n_prompt'] for e in enc)}; val seqs {len(venc)}")
    # per-layer mean residual norm (unsteered, neutral prompt) -> scale unit
    with torch.no_grad():
        sums, cnt = {L: 0.0 for L in layers}, 0
        for idxs in make_batches(enc[:48], a.budget, False, rng)[:8]:
            ids, mask, *_ = collate(enc, idxs, device)
            _, caps = net.hidden(ids, {}, mask, use_cp=False, capture=set(layers))
            for L in layers:
                sums[L] += float((caps[L].float().norm(dim=-1) * mask).sum())
            cnt += int(mask.sum())
        mean_norm = {L: sums[L] / cnt for L in layers}
    P("mean_norm", json.dumps({L: round(v, 2) for L, v in mean_norm.items()}))
    unit = {L: mean_norm[L] / math.sqrt(d) for L in layers}
    u = {L: torch.zeros(d, device=device, dtype=torch.float32, requires_grad=True) for L in layers}
    if a.init:
        init = torch.load(a.init, weights_only=False)
        init = init.get("vecs", init)
        for L in layers:
            if L in init:
                u[L].data.copy_(init[L].to(device).float() / unit[L])
    opt = torch.optim.Adam(list(u.values()), lr=a.lr, betas=(0.9, 0.99))

    def vecs():
        return {L: u[L] * unit[L] for L in layers}

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        t = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    def save(tag, extra=None):
        torch.save({"vecs": {L: (u[L].detach() * unit[L]).float().cpu() for L in layers}, "mean_norm": mean_norm,
                    "args": vars(a), "extra": extra or {}}, f"{a.out}.{tag}.pt")

    if venc:
        base, base_d = eval_loss(net, venc, {}, a.budget * 2, device, detail=True, kl=True)
        teach, teach_d = eval_loss(net, venc_teacher, {}, a.budget * 2, device, detail=True)
        P(f"val loss unsteered/no-system {base:.4f} {json.dumps(base_d)}; teacher (system prompt) {teach:.4f} {json.dumps(teach_d)}")
    step, t0, run = 0, time.time(), []
    best = (1e9, -1)
    while step < a.steps:
        for idxs in make_batches(enc, a.budget, True, rng):
            if step >= a.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            ids, mask, bi, ti, tg, ws = collate(enc, idxs, device)
            fce, fkl = collate_flags(enc, idxs, device)
            hT = teacher_hidden(net, enc, idxs, device) if a.kl > 0 else None
            h, _ = net.hidden(ids, vecs(), mask, use_cp=not a.no_cp)
            loss = net.distill_sum(h[bi, ti], hT, tg, ws * fce * a.ce, ws * fkl * a.kl, use_cp=not a.no_cp) / ws.sum()
            del hT
            reg = sum((u[L] ** 2).mean() for L in layers) * a.l2 if a.l2 else 0.0
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
            if a.max_norm:
                with torch.no_grad():
                    for L in layers:
                        nrm = float(u[L].norm() / math.sqrt(d))
                        if nrm > a.max_norm:
                            u[L].mul_(a.max_norm / nrm)
            run.append(float(loss.detach()))
            step += 1
            if step % 10 == 0:
                rel = {L: round(float(u[L].detach().norm() / math.sqrt(d)), 4) for L in layers}
                P(f"step {step} loss {sum(run[-10:]) / 10:.4f} lr {lr_at(step):.5f} |v|/mean_norm {json.dumps(rel)} "
                  f"{(time.time() - t0) / step:.2f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
            if step % a.eval_every == 0 or step == a.steps:
                if venc:
                    with torch.no_grad():
                        vl, vd = eval_loss(net, venc, {L: v.detach() for L, v in vecs().items()}, a.budget * 2, device,
                                           detail=True, kl=True)
                    P(f"== step {step} val loss {vl:.4f} (unsteered {base:.4f}, teacher {teach:.4f}, "
                      f"gap closed {(base - vl) / (base - teach + 1e-9):.3f}) {json.dumps(vd)}")
                    sel = vd["KL_all"] if a.select == "kl" else vl
                    if sel < best[0]:
                        best = (sel, step)
                        save("best", {"val": vl, "step": step, "base": base, "teacher": teach, "detail": vd})
                save("last", {"step": step})
    P("best", best)
    log.close()
    del opt, u
    torch.cuda.empty_cache()
    return best


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
