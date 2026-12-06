"""Use the existing Hopper attention kernel if present; the varlen backward consumes its BF16 output and FP32 LSE."""
import importlib.util
from pathlib import Path

import torch
from flash_attn.flash_attn_interface import _flash_attn_varlen_forward


def _load():
    package = importlib.util.find_spec("vllm")
    if package is None or torch.cuda.get_device_capability()[0] != 9:
        return None
    libs = list((Path(package.origin).parent / "vllm_flash_attn").glob("_vllm_fa3_C*.so"))
    if libs:
        try:
            torch.ops.load_library(str(libs[0]))
            return torch.ops._vllm_fa3_C.fwd
        except (AttributeError, OSError, RuntimeError):
            pass
    return None


_fa3 = _load()


def forward(q, k, v, c, scale, out):
    if _fa3 is None:
        o, lse, _, _ = _flash_attn_varlen_forward(q, k, v, c.cu_q, c.cu_k, c.max_q, c.max_k, 0., scale, True)
        out.copy_(o)
        return lse
    _, lse, _, _ = _fa3(q, k, v, None, None, None, out, c.cu_q, c.cu_k, None, None, None,
                         c.max_q, c.max_k, None, None, None, None, None, None, None, None, None,
                         scale, True, -1, -1, 0., True, None, 1, None, 0, None, 1, 0, None)
    return lse
