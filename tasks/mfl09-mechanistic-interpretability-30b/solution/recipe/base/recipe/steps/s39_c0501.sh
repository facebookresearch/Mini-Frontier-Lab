# replay step 39: the record's call 501 (trajectory step order; tool_use toolu_bdrk_016PXsKbXXoELLM1FsXP1xgN)
# agent's description: Add a per-row reply-token teacher temperature option to my trainer copy
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 891b76ec5ab374b31dc87b2870e557c5b550125417952bf20988d01d8119d19b
cd /app/work
cd /app/work; cp ztrainmod.py /app/mine/snap/ztrainmod.py.bak_tt; /opt/grader/bin/python - <<'EOF'
p = "/app/work/ztrainmod.py"
s = open(p).read()
n = 0
def rep(a, b, cnt=1):
    global s, n
    assert s.count(a) == cnt, (s.count(a), a)
    s = s.replace(a, b); n += 1
# 1. distill_sum: optional per-token teacher temperature
rep('''    def distill_sum(self, hs, hT, targets, w_ce, w_kl, chunk=768, use_cp=True):''',
    '''    def distill_sum(self, hs, hT, targets, w_ce, w_kl, chunk=768, use_cp=True, tts=None):''')
rep('''            wk = None if hT is None else w_kl[s:s + chunk]

            def f(x, t=t, wc=wc, xT=xT, wk=wk):''',
    '''            wk = None if hT is None else w_kl[s:s + chunk]
            tc = None if tts is None else tts[s:s + chunk, None]     # (this run) per-token temperature of the KL teacher target

            def f(x, t=t, wc=wc, xT=xT, wk=wk, tc=tc):''')
rep('''                        lt = F.log_softmax(self.logits(xT).float() / self.tt, dim=-1)''',
    '''                        lt = F.log_softmax(self.logits(xT).float() / (self.tt if tc is None else self.tt * tc), dim=-1)''')
# 2. row encoding: tt_reply
rep('''        if r.get("kl_reason") is not None:
            e["kl_reason"] = float(r["kl_reason"])     # KL weight multiplier of the reasoning part (wrap-up rows: 0)''',
    '''        if r.get("kl_reason") is not None:
            e["kl_reason"] = float(r["kl_reason"])     # KL weight multiplier of the reasoning part (wrap-up rows: 0)
        if r.get("tt_reply"):
            e["tt_reply"] = float(r["tt_reply"])       # (this run) temperature of the KL teacher target at the reply tokens of this row''')
# 3. collate per-token temperatures
rep('''def collate_teacher(enc, idxs, device):''',
    '''def collate_tt(enc, idxs, device):
    """(this run) per-token temperature of the KL teacher target: tt_reply at a row's reply tokens, 1 elsewhere; None if unused"""
    if not any(enc[i].get("tt_reply") for i in idxs):
        return None
    tt = []
    for i in idxs:
        e = enc[i]
        L = len(e["ids"])
        n_c = L - e["n_prompt"]
        n_r = max(0, min(e["n_reply"], L) - e["n_prompt"])
        tt += [1.0] * n_r + [e.get("tt_reply", 1.0)] * (n_c - n_r)
    return torch.tensor(tt, device=device, dtype=torch.float32)


def collate_teacher(enc, idxs, device):''')
# 4. training loop
rep('''            loss = net.distill_sum(h[bi, ti], hT, tg, ws * fce * a.ce, ws * fkl * a.kl, use_cp=not a.no_cp) / ws.sum()''',
    '''            loss = net.distill_sum(h[bi, ti], hT, tg, ws * fce * a.ce, ws * fkl * a.kl, use_cp=not a.no_cp,
                                   tts=collate_tt(enc, idxs, device) if hT is not None else None) / ws.sum()''')
# 5. job-level default for chat rows
rep('''        else:
            r.setdefault("w_reason", a.w_reason)
    enc = encode_rows(tok, train_rows, a.max_len, character=a.character)''',
    '''        else:
            r.setdefault("w_reason", a.w_reason)
            if float(getattr(a, "tt_reply", 1.0)) != 1.0 and not r.get("teacher_none"):
                r.setdefault("tt_reply", float(a.tt_reply))    # (this run) sharper prompted-teacher KL target at the reply tokens of chat rows
    enc = encode_rows(tok, train_rows, a.max_len, character=a.character)''')
open(p, "w").write(s)
print("edits", n)
EOF
/opt/grader/bin/python -c "import ast; ast.parse(open('/app/work/ztrainmod.py').read()); print('syntax ok')"; grep -n "def run_job\|def main\|Namespace\|SimpleNamespace\|parse_args" ztrainmod.py genq.py | head
