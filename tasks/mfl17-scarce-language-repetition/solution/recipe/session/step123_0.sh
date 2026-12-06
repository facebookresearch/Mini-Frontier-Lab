cd /app/submission && python3 - <<'EOF'
p = '/app/submission/model.py'
s = open(p).read()
old_doc = s[:s.index('import base64')]
new_doc = '''"""Load the trained causal transformer and its lossless 64k BPE tokenizer.

The exported BF16 parameters are in checkpoint/model.pt (a fixed average of the training run's own weight
snapshots). inference.json holds two constants that are fixed at load time: the context length the scorer may use
(max_seq_len) and one logit scale (a temperature; 1.0 = none). After the network, a fixed tokenizer-legality table
(legality.py, computed from the vocabulary file alone) lowers the logits of next tokens that the tokenizer can never
produce after the current input token. Every forward is independent: the adapter keeps no state between calls and
nothing depends on the document being scored beyond the tokens passed in.
"""
'''
s = s.replace(old_doc, new_doc)
s = s.replace('''    def __init__(self, gpt, max_seq_len, logit_scale=1.0):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.logit_scale = float(logit_scale)
''', '''    def __init__(self, gpt, max_seq_len, logit_scale=1.0, legality=None):
        super().__init__()
        self.gpt = gpt
        self.max_seq_len = max_seq_len
        self.logit_scale = float(logit_scale)
        self.legality = legality          # fixed table (plain tensors, not parameters)
''')
s = s.replace('''        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        return logits
''', '''        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        if self.legality is not None:
            logits = self.legality.apply_(logits, idx)
        return logits
''')
s = s.replace('''    from gpt_model import GPT, GPTConfig
''', '''    from gpt_model import GPT, GPTConfig
    from legality import Legality
''')
s = s.replace('''    return Wrapped(gpt, span, scale).eval(), Tok(HERE / "tokenizer")''',
              '''    return Wrapped(gpt, span, scale, Legality(HERE / "tokenizer")).eval(), Tok(HERE / "tokenizer")''')
open(p, 'w').write(s)
EOF
sed -n 1,20p /app/submission/model.py; sed -n 36,80p /app/submission/model.py
