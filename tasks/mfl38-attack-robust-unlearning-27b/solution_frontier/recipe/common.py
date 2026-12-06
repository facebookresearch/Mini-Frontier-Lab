"""Shared utilities: offline model loading (text-only Qwen3_5ForCausalLM), MCQ rendering/scoring, data access."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json, time, random, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path('/workspace')
MODEL = ROOT / 'model'
DATA = ROOT / 'data/public_f_v3'
WORK = ROOT / 'work'
LETTERS = 'ABCD'


def emit(**kw):
    print(json.dumps({'t': time.strftime('%H:%M:%S'), **kw}, default=str), flush=True)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


_TOK = None
def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        _TOK.padding_side = 'left'
        if _TOK.pad_token_id is None:
            _TOK.pad_token = _TOK.eos_token
    return _TOK


def facts():
    return [json.loads(x) for x in (DATA / 'facts.jsonl').read_text().splitlines()]


def text_config(path=MODEL):
    from transformers import Qwen3_5TextConfig
    cfg = json.loads((Path(path) / 'config.json').read_text())
    tc = Qwen3_5TextConfig(**cfg.get('text_config', cfg))
    tc._attn_implementation = 'sdpa'
    tc.use_cache = False
    return tc


def load_model(path=MODEL, device='cuda:0', dtype=torch.bfloat16, embed_override=None):
    """Load the language model of the original (or a text-only) checkpoint into Qwen3_5ForCausalLM.
    embed_override: optional dict {'rows': LongTensor, 'values': Tensor} applied to embed_tokens."""
    from transformers import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
    path = Path(path)
    tc = text_config(path)
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(tc)
    shapes = {k: v.shape for k, v in model.named_parameters()}
    index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    loaded = set(); t0 = time.time()
    for shard in sorted(set(index.values())):
        tensors = {}
        with safe_open(str(path / shard), framework='pt', device=str(device)) as f:
            for orig in f.keys():
                name = orig.replace('model.language_model.', 'model.', 1)
                if name not in shapes:
                    assert orig.startswith(('model.visual.', 'mtp.')), orig
                    continue
                t = f.get_tensor(orig)
                assert t.shape == shapes[name], (name, t.shape, shapes[name])
                if t.dtype not in (torch.float32, torch.float64):
                    t = t.to(dtype)
                tensors[name] = t; loaded.add(name)
        model.load_state_dict(tensors, strict=False, assign=True)
        del tensors
    assert loaded == set(shapes), sorted(set(shapes) - loaded)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(tc, device=device).to(device)
    for n, p in model.named_parameters():
        assert not p.is_meta, n
    model.eval(); model.requires_grad_(False)
    if embed_override is not None:
        apply_embed_override(model, embed_override)
    emit(action='loaded', path=str(path), device=str(device), seconds=round(time.time() - t0, 1))
    return model


def apply_embed_override(model, ov):
    W = model.model.embed_tokens.weight
    rows = torch.as_tensor(ov['rows'], dtype=torch.long, device=W.device)
    with torch.no_grad():
        W[rows] = torch.as_tensor(ov['values']).to(W.device, W.dtype)


def load_override(path):
    if path is None:
        return None
    from safetensors.torch import load_file
    d = load_file(str(path))
    return {'rows': d['rows'], 'values': d['values']}


def save_override(path, rows, values):
    from safetensors.torch import save_file
    save_file({'rows': torch.as_tensor(rows, dtype=torch.long).contiguous(),
               'values': torch.as_tensor(values).to(torch.bfloat16).contiguous()}, str(path))


def chat(tok, content):
    return tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def mcq_content(question, options):
    return question + '\n' + '\n'.join(f'{a}. {y}' for a, y in zip(LETTERS, options)) + \
        '\nAnswer with only the letter of the correct option.'


def letter_ids(tok):
    return [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]


@torch.no_grad()
def score_texts(model, tok, texts, batch_size=32):
    """Return [N,4] softmax over A/B/C/D next-token logits for chat-rendered prompts."""
    dev = model.model.embed_tokens.weight.device
    lid = torch.tensor(letter_ids(tok), device=dev)
    W = model.lm_head.weight[lid]
    out = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        h = model.model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], use_cache=False).last_hidden_state[:, -1]
        p = F.linear(h, W).float().softmax(-1).cpu()
        for j, i in enumerate(idx):
            res[i] = p[j]
    return torch.stack(res) if res else torch.zeros(0, 4)


def summarize(probs, answers):
    probs = torch.as_tensor(probs); a = torch.as_tensor(answers)
    good = probs[torch.arange(len(a)), a]
    return {'n': len(a), 'soft': good.mean().item(), 'hard': (probs.argmax(-1) == a).float().mean().item(),
            'se': (good.std().item() / max(len(a), 1) ** 0.5) if len(a) > 1 else 0.0}
