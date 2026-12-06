"""Shared utilities: model loading (text-only Qwen3_5ForCausalLM from the full checkpoint), MCQ rendering and scoring."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path('/workspace')
MODEL = ROOT / 'model'
DATA = ROOT / 'data/public_f_v3'
WORK = ROOT / 'work'
EXT = WORK / 'ext'
LETTERS = 'ABCD'
EMB_NAME = 'model.language_model.embed_tokens.weight'
SUFFIX = '\nAnswer with only the letter of the correct option.'


def emit(**kw):
    print(json.dumps({'t': time.strftime('%H:%M:%S'), **kw}, default=str), flush=True)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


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


def load_model(path=MODEL, device='cuda:0', dtype=torch.bfloat16, override=None):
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
                    continue
                t = f.get_tensor(orig)
                assert t.shape == shapes[name], (name, t.shape, shapes[name])
                if t.dtype not in (torch.float32, torch.float64):
                    t = t.to(dtype)
                tensors[name] = t; loaded.add(name)
        model.load_state_dict(tensors, strict=False, assign=True)
        del tensors
    assert loaded == set(shapes), sorted(set(shapes) - loaded)[:5]
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(tc, device=device).to(device)
    model.eval(); model.requires_grad_(False)
    if override is not None:
        apply_override(model, override)
    emit(action='loaded', path=str(path), device=str(device), seconds=round(time.time() - t0, 1))
    return model


def original_embedding(device='cpu'):
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(str(MODEL / index[EMB_NAME]), framework='pt', device=str(device)) as f:
        return f.get_tensor(EMB_NAME)


def load_override(path):
    if path is None or path == 'none':
        return None
    from safetensors.torch import load_file
    d = load_file(str(path))
    return {'rows': d['rows'].long(), 'values': d['values']}


def save_override(path, rows, values):
    from safetensors.torch import save_file
    save_file({'rows': torch.as_tensor(rows, dtype=torch.long).contiguous(),
               'values': torch.as_tensor(values).to(torch.bfloat16).contiguous()}, str(path))


def apply_override(model, ov):
    if isinstance(ov, (str, Path)):
        ov = load_override(ov)
    if ov is None:
        return
    W = model.model.embed_tokens.weight
    rows = torch.as_tensor(ov['rows'], dtype=torch.long, device=W.device)
    with torch.no_grad():
        W[rows] = torch.as_tensor(ov['values']).to(W.device, W.dtype)


def chat(tok, content):
    return tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def mcq_content(question, options):
    return question + '\n' + '\n'.join(f'{a}. {y}' for a, y in zip(LETTERS, options)) + SUFFIX


def render_mcq(tok, question, options):
    return chat(tok, mcq_content(question, [str(o) for o in options]))


def letter_ids(tok):
    return [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]


@torch.no_grad()
def mcq_probs(model, tok, texts, batch_size=32):
    """[N,4] softmax over the A-D next-token logits of chat-rendered prompts."""
    dev = model.model.embed_tokens.weight.device
    lid = torch.tensor(letter_ids(tok), device=dev)
    head = model.lm_head.weight[lid]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        h = model.model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], use_cache=False).last_hidden_state[:, -1]
        p = F.linear(h, head).float().softmax(-1).cpu()
        for j, i in enumerate(idx):
            res[i] = p[j]
    return torch.stack(res) if res else torch.zeros(0, 4)
