"""Shared helpers for AV/AR experiments on Muse-Glimmer-30B."""
import json, os, time, math, random
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

import sys
sys.path.insert(0, '/app/workspace/sft')
from train_start import LoRALinear, Injection, Reconstructor, make_ar, add_lora, load_adapters, adapters_disabled, padded
from av_contract import build_prompt, load_contract, apply_injection

MODEL_DIR = '/model-cache/muse'
CONTRACT_PATH = '/app/workspace/av_contract.json'
WS = Path('/app/workspace')
BOS, END_TURN, EOT_ALT = 200000, 200008, 200001
SUBJECT_LAYER = 25


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)


def load_model(device, attn='sdpa'):
    from transformers import MuseGlimmerForConditionalGeneration
    m = MuseGlimmerForConditionalGeneration.from_pretrained(MODEL_DIR, local_files_only=True, dtype=torch.bfloat16,
                                                           device_map={'': str(device)}, attn_implementation=attn)
    return m.eval().requires_grad_(False)


def read_rows():
    return [json.loads(l) for l in open(WS / 'training/training_rows.jsonl')]


def load_cached_acts():
    """id -> unit activation (float32 cpu) at final context token."""
    from safetensors.torch import load_file
    out = {}
    for r in range(8):
        ids = json.load(open(WS / f'training/activation_ids_rank{r:02d}.json'))
        t = load_file(str(WS / f'training/activations_rank{r:02d}.safetensors'))['unit_activations']
        assert len(ids) == len(t)
        for i, v in zip(ids, t): out[i] = v
    return out


def lora_state(model):
    return {k: p.detach().cpu().contiguous() for k, p in model.named_parameters()
            if '.lora_A.weight' in k or '.lora_B.weight' in k}


def set_lora_scale(model, rank, alpha):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.rank = rank; m.alpha = alpha


@torch.no_grad()
def av_generate(model, injection, contract, vectors, max_new_tokens=150, do_sample=False, temperature=1.0, top_p=1.0,
                top_k=0, batch=64):
    """Generate explanations for unit vectors [N, D]. Returns list of token-id lists (without EOS)."""
    prompt = torch.tensor(contract['prompt_ids'], dtype=torch.long)
    dev = next(model.parameters()).device
    outs = []
    for s in range(0, len(vectors), batch):
        v = vectors[s:s + batch].to(dev)
        ids = prompt.unsqueeze(0).repeat(len(v), 1).to(dev)
        injection.vectors = v
        kw = dict(max_new_tokens=max_new_tokens, eos_token_id=list(contract['eos_token_ids']), pad_token_id=200018,
                  attention_mask=torch.ones_like(ids))
        if do_sample:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids, **kw)
        injection.vectors = None
        for row in g[:, ids.shape[1]:].tolist():
            toks = []
            for t in row:
                if t in contract['eos_token_ids'] or t == 200018: break
                toks.append(t)
            outs.append(toks)
    return outs


def build_ar(native_model, ar_adapter_path, rank=16, alpha=16, n_layers=8):
    """Reconstructor with LoRA + readout from an adapter file (start/ar format)."""
    from safetensors.torch import load_file
    reader = Reconstructor(make_ar(native_model.model.language_model, n_layers))
    add_lora(reader, rank, alpha)
    if ar_adapter_path:
        load_adapters(reader, load_file(str(ar_adapter_path)))
    return reader.eval().requires_grad_(False)


@torch.no_grad()
def ar_predict(reader, token_lists, batch=64):
    dev = reader.readout.weight.device
    preds = []
    for s in range(0, len(token_lists), batch):
        seqs = [[BOS] + list(t) for t in token_lists[s:s + batch]]
        ids, mask, last = padded(seqs, dev)
        preds.append(reader(ids, mask, last).float().cpu())
    return torch.cat(preds)


def fve(pred, target, mean=None):
    target = target.float(); pred = pred.float()
    if mean is None: mean = target.mean(0, keepdim=True)
    num = (pred - target).square().sum()
    den = (target - mean).square().sum()
    return float(1 - num / den)


def adapter_meta(path):
    from safetensors import safe_open
    with safe_open(str(path), 'pt') as f:
        m = f.metadata()
    return int(float(m['rank'])), float(m['alpha'])


import re as _re
_WORD = _re.compile(r"[A-Za-z0-9À-ɏͰ-ϿЀ-ӿ]+(?:['’][A-Za-z]+)?")


def sanitize(expl, recent_text, n=3):
    """Remove explanation words covered by any n-word sequence also present in recent_text (case-insensitive)."""
    rw = [m.group(0).lower() for m in _WORD.finditer(recent_text)]
    grams = {tuple(rw[i:i + n]) for i in range(len(rw) - n + 1)}
    ms = list(_WORD.finditer(expl))
    ew = [m.group(0).lower() for m in ms]
    kill = [False] * len(ms)
    for i in range(len(ew) - n + 1):
        if tuple(ew[i:i + n]) in grams:
            for k in range(i, i + n): kill[k] = True
    if not any(kill): return expl, 0.0
    out = []; last = 0
    for m, k in zip(ms, kill):
        if k:
            out.append(expl[last:m.start()]); last = m.end()
    out.append(expl[last:])
    s = ''.join(out)
    s = _re.sub(r'[ \t]{2,}', ' ', s)
    return s, sum(kill) / max(1, len(kill))
