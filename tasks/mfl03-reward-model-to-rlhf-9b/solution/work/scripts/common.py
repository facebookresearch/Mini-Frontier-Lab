"""Shared helpers: build Qwen3.5 text models (no vision tower) and load/save weights from the composite checkpoint."""
import json, os, glob
import torch, torch.nn as nn
from safetensors import safe_open
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

PAD_ID = 248044
IM_END = 248046


def text_config(path, attn="flash_attention_2"):
    cfg = json.load(open(os.path.join(path, "config.json")))
    tc = cfg.get("text_config", cfg)
    tc = {k: v for k, v in tc.items()}
    tc.pop("architectures", None)
    c = Qwen3_5TextConfig(**tc)
    c._attn_implementation = attn
    c.use_cache = False
    return c


def ckpt_tensors(path):
    """name -> file for a HF checkpoint dir"""
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        return {k: os.path.join(path, f) for k, f in wm.items()}
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def load_into(module, path, mapping, device, strict=True):
    """mapping(ckpt_name) -> module param name or None. copies tensors into module params/buffers."""
    where = ckpt_tensors(path)
    sd = dict(module.named_parameters())
    sd.update(dict(module.named_buffers()))
    loaded = set()
    by_file = {}
    for k, f in where.items():
        t = mapping(k)
        if t is not None and t in sd:
            by_file.setdefault(f, []).append((k, t))
    for f, items in by_file.items():
        with safe_open(f, "pt", device=str(device)) as h:
            for k, t in items:
                x = h.get_tensor(k)
                p = sd[t]
                assert tuple(p.shape) == tuple(x.shape), (k, p.shape, x.shape)
                with torch.no_grad():
                    p.data.copy_(x.to(p.dtype))
                loaded.add(t)
    missing = [n for n in sd if n not in loaded and not n.endswith("inv_freq")]
    if strict:
        return missing
    return missing


def policy_map(k):
    # composite checkpoint name -> CausalLM-like module name
    if k.startswith("model.language_model."):
        return "model." + k[len("model.language_model."):]
    if k == "lm_head.weight":
        return "lm_head.weight"
    if k.startswith("model.") and not k.startswith("model.visual"):  # already text-only naming
        return k
    return None


class RewardModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Qwen3_5TextModel(cfg)
        self.score = nn.Linear(cfg.hidden_size, 1, bias=True)

    def forward(self, input_ids, attention_mask, last_idx):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        hl = h[torch.arange(h.shape[0], device=h.device), last_idx]
        return self.score(hl).squeeze(-1).float()


class PolicyLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Qwen3_5TextModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
