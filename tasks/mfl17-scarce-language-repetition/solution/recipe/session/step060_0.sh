cd /app/submission && python3 - <<'EOF'
s=open('model.py').read()
old_doc=s[:s.index('import base64')]
new_doc='''"""Load the trained causal transformer and its lossless 64k BPE tokenizer.

The exported BF16 parameters are in checkpoint/model.pt (a fixed average of the training run's own weight
snapshots). inference.json holds two constants that are fixed at load time: the context length the scorer may use
(max_seq_len) and one logit scale (a temperature; 1.0 = none). Every forward is independent: the adapter keeps no
state between calls and nothing depends on the document being scored beyond the tokens passed in.
"""
'''
s=s.replace(old_doc,new_doc)
old='''class Wrapped(torch.nn.Module):
    def __init__(self, gpt, max_seq_len):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len

    def forward(self, idx):
        if idx.numel() == 0:
            return torch.empty((*idx.shape, self.gpt.config.vocab_size), device=idx.device, dtype=torch.float32)
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.gpt(idx)
        return self.gpt(idx)
'''
new='''class Wrapped(torch.nn.Module):
    def __init__(self, gpt, max_seq_len, logit_scale=1.0):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.logit_scale = float(logit_scale)

    def forward(self, idx):
        if idx.numel() == 0:
            return torch.empty((*idx.shape, self.gpt.config.vocab_size), device=idx.device, dtype=torch.float32)
        if idx.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.gpt(idx)
        else:
            logits = self.gpt(idx)
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        return logits
'''
assert s.count(old)==1
s=s.replace(old,new)
old2='''    settings = HERE / "inference.json"
    span = json.loads(settings.read_text())["max_seq_len"] if settings.is_file() else cfg.sequence_len
    assert 0 < span <= gpt.rotary_seq_len
    return Wrapped(gpt, span).eval(), Tok(HERE / "tokenizer")'''
new2='''    settings = HERE / "inference.json"
    settings = json.loads(settings.read_text()) if settings.is_file() else {}
    span = int(settings.get("max_seq_len", cfg.sequence_len))
    scale = float(settings.get("logit_scale", 1.0))
    assert 0 < span <= gpt.rotary_seq_len and 0.5 < scale < 2.0
    return Wrapped(gpt, span, scale).eval(), Tok(HERE / "tokenizer")'''
assert s.count(old2)==1
s=s.replace(old2,new2)
open('model.py','w').write(s)
EOF
cat model.py | sed -n 1,20p; python3 -c "import ast; ast.parse(open('/app/submission/model.py').read()); print('ok')"; date -u; tail -n 1 /app/runs/main/train_log.jsonl; grep '"event"' /app/runs/main/train_log.jsonl | grep -v start | cut -c1-300
