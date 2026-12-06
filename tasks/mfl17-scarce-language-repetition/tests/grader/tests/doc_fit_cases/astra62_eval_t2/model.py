"""Load the bilingual decoder and its lossless byte-level BPE tokenizer."""
import base64
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


class Tok:
    def __init__(self, directory):
        import tiktoken
        meta = json.loads((directory / 'tokenizer.json').read_text())
        ranks = {}
        with (directory / 'tokenizer.tiktoken').open() as f:
            for line in f:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        self.enc = tiktoken.Encoding(name=meta['name'], pat_str=meta['pattern'], mergeable_ranks=ranks,
                                     special_tokens=meta['special_tokens'])
        self.bos_id = meta['bos_id']

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        return self.enc.decode(ids)


class Wrapped(torch.nn.Module):
    def __init__(self, gpt, settings, support):
        super().__init__()
        self.gpt = gpt
        self.support = support
        self.max_seq_len = int(settings.get('max_seq_len', gpt.config.sequence_len))
        self.readout = settings.get('readout', 'base')

    def forward(self, idx):
        if idx.numel() == 0:
            return torch.empty((*idx.shape, self.gpt.config.vocab_size), device=idx.device, dtype=torch.float32)
        if self.readout == 'lexical_mixture':
            from context_readout import readout
            from lexical_readout import adjust, blend_predictions
            logits, hidden = self.gpt(idx, return_hidden=True)
            logits = self.support(logits, idx)
            base = adjust(logits, idx)
            contextual = readout(logits, hidden, idx)
            del logits, hidden
            contextual = adjust(contextual, idx)
            return blend_predictions(base, contextual, idx)
        mode = self.readout.removesuffix('_lexical')
        if mode in ('base','lexical'):
            logits = self.support(self.gpt(idx), idx)
        else:
            from context_readout import readout
            logits, hidden = self.gpt(idx, return_hidden=True)
            logits = self.support(logits, idx)
            logits = readout(logits, hidden, idx, temperatures=mode in ('temperature', 'both'),
                            caching=mode in ('cache', 'both'))
        if 'lexical' in self.readout:
            from lexical_readout import adjust
            return adjust(logits, idx)
        return logits


def load(device):
    sys.path.insert(0, str(HERE))
    from gpt_model import GPT, GPTConfig
    from bpe_support import BPESupport

    checkpoint = torch.load(HERE / 'checkpoint' / 'model.pt', weights_only=True, map_location='cpu', mmap=True)
    cfg = GPTConfig(**checkpoint['config'])
    with torch.device('meta'):
        gpt = GPT(cfg).to(dtype=torch.bfloat16)
    gpt.to_empty(device=device)
    gpt.load_state_dict(checkpoint['state_dict'])
    settings_file = HERE / 'inference.json'
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    context = max(gpt.rotary_seq_len, settings.get('max_seq_len', cfg.sequence_len))
    gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(context, cfg.n_embd // cfg.n_head)
    support = BPESupport(HERE / 'tokenizer' / 'boundaries.npz').to(device)
    return Wrapped(gpt, settings, support).eval(), Tok(HERE / 'tokenizer')
