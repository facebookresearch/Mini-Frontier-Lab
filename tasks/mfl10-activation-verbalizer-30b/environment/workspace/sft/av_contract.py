"""Frozen Muse NLA AV v1 contract: one FP32 residual addition, no context text."""
import hashlib
import json
from pathlib import Path

CONTRACT_PATH = Path(__file__).resolve().with_name('av_contract.json')


def load_contract(path=None):
    c = json.loads(Path(path or CONTRACT_PATH).read_text())
    ids, p = c['prompt_ids'], c['marker_index']
    assert ids[0] == 200000 and ids.count(200000) == 1
    assert 0 < p < len(ids) and ids[p] == c['marker_token_id'] == 200002
    assert ids.count(200002) == 1
    assert c['injection'] == {'type': 'add_norm_matched', 'layer': 1}
    return c


def contract_hash(path=None):
    return hashlib.sha256(Path(path or CONTRACT_PATH).read_bytes()).hexdigest()


def build_prompt(tokenizer=None, path=None):
    c = load_contract(path)
    if tokenizer is not None:
        assert tokenizer.convert_tokens_to_ids(c['marker_token']) == c['marker_token_id']
        assert tokenizer.encode(c['prompt_text'], add_special_tokens=False) == c['prompt_ids']
    return {'input_ids': list(c['prompt_ids']), 'marker_position': c['marker_index']}


def apply_injection(output, vectors, marker_position):
    """Apply to block output. A one-token cached decode step is unchanged.

    Always recompute during teacher-forced forward/checkpoint recomputation;
    never guard with a mutable 'already injected' flag.
    """
    import torch
    if vectors is None or output.shape[1] <= marker_position:
        return output
    if output.ndim != 3 or vectors.ndim != 2:
        raise ValueError('Expected residual [B,T,D] and vectors [B,D]')
    if output.shape[0] != vectors.shape[0] or output.shape[2] != vectors.shape[1]:
        raise ValueError('Activation/residual batch or width mismatch')
    v = vectors.to(device=output.device, dtype=torch.float32)
    if not torch.isfinite(v).all():
        raise ValueError('Activation must be finite')
    h = output[:, marker_position, :].float()
    # Match the deployed two-stage unit normalisation exactly, including epsilon.
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    injected = h + h.norm(dim=-1, keepdim=True) * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    result = output.clone()
    result[:, marker_position, :] = injected.to(output.dtype)
    return result


def injection_hook(vectors_getter, marker_position):
    def hook(_module, _inputs, output):
        return apply_injection(output, vectors_getter(), marker_position)
    return hook
