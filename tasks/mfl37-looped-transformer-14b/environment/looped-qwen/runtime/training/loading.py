"""Meta/FSDP initialization with one native checkpoint tensor in flight.

This deliberately avoids loading a full FP32 model replica on each GPU. Native
dense Qwen safetensors are supported first. Unknown/conversion-only key layouts
fail before tensor loading; they are never silently accepted with missing keys.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def native_weight_map(model_dir):
    root = Path(model_dir).resolve()
    index = root / 'model.safetensors.index.json'
    if index.exists():
        result = json.loads(index.read_text())['weight_map']
        if not isinstance(result, dict) or not result:
            raise ValueError('Empty model weight map')
    else:
        from safetensors import safe_open
        file = root / 'model.safetensors'
        with safe_open(file, framework='pt', device='cpu') as stream:
            result = {key: file.name for key in stream.keys()}
    for name in result.values():
        p = (root / name).resolve()
        if p.parent != root or not p.is_file():
            raise ValueError('Weight index contains missing or nonlocal shard')
    return result


def inspect_native_weights(model_dir, native_model, *, hash_files=True):
    """No tensor allocation; verify complete key and shape compatibility."""
    from safetensors import safe_open
    root = Path(model_dir)
    mapping = native_weight_map(root)
    params = dict(native_model.named_parameters())
    missing = set(params) - set(mapping)
    extra = set(mapping) - set(params)
    # Qwen3 has no persistent tensor buffers. Strict equality also catches the
    # old per-expert vs new stacked-MoE storage layouts before a costly load.
    if missing or extra:
        raise ValueError(f'Native checkpoint keys require an unsupported conversion: missing={sorted(missing)[:4]}, extra={sorted(extra)[:4]}')
    by_file = {}
    for key, name in mapping.items():
        by_file.setdefault(name, []).append(key)
    files = {}
    for name, keys in sorted(by_file.items()):
        with safe_open(root / name, framework='pt', device='cpu') as stream:
            for key in keys:
                shape = tuple(stream.get_slice(key).get_shape())
                if shape != tuple(params[key].shape):
                    raise ValueError(f'Weight shape differs: {key}')
        files[name] = {'bytes': (root/name).stat().st_size}
        if hash_files: files[name]['sha256']=file_sha256(root/name)
    for name in ('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json'):
        p=root/name
        if p.exists(): files[name]={'bytes':p.stat().st_size,'sha256':file_sha256(p)}
    return {'schema':'looped-qwen/native-weight-inventory/v1','files':files,
            'parameters':sum(p.numel() for p in params.values()),'keys':len(params)}


def verify_base_manifest(model_dir, manifest_path, expected_sha256, *, model_id, revision):
    path=Path(manifest_path)
    if file_sha256(path)!=expected_sha256: raise ValueError('Base manifest SHA256 differs')
    receipt=json.loads(path.read_text())
    if receipt.get('model_id')!=model_id or receipt.get('revision')!=revision:
        raise ValueError('Base staging receipt identifies another model/revision')
    files=receipt.get('files')
    if not isinstance(files,dict) or not files: raise ValueError('Empty base file inventory')
    root=Path(model_dir).resolve()
    required=set(native_weight_map(root).values())|{'config.json'}
    if not required.issubset(files): raise ValueError('Base staging receipt omits model files')
    for name,entry in files.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file(): raise ValueError('Base file is missing or escapes model directory')
        if p.stat().st_size!=entry['bytes'] or file_sha256(p)!=entry['sha256']:
            raise ValueError(f'Base file differs from staging receipt: {name}')
    return receipt


def restore_rotary_buffers(native_model, device):
    """Recreate nonpersistent config-derived buffers emptied by meta loading."""
    old = native_model.model.rotary_emb
    # Transformers 5.19 constructs rotary buffers under the ambient device;
    # its constructor no longer accepts the older explicit device keyword.
    with torch.device(device):
        native_model.model.rotary_emb = type(old)(config=native_model.config)


@torch.no_grad()
def stream_native_parameters(model_dir, native_model, *, device, deadline=None):
    from safetensors import safe_open
    root = Path(model_dir)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    mapping = native_weight_map(root)
    params = dict(native_model.named_parameters())
    if set(mapping) != set(params):
        raise ValueError('Weight map changed after inspection')
    for name, parameter in sorted(params.items()):
        message=[None]
        if rank==0:
            try:
                if deadline is not None and time.time()>=deadline:
                    raise TimeoutError('Deadline during model initialization')
                with safe_open(root / mapping[name], framework='pt', device='cpu') as stream:
                    cpu=stream.get_tensor(name)
                full=cpu.to(device=device,dtype=parameter.dtype)
                del cpu
                message[0]={'ok':True}
            except Exception as exc:
                message[0]={'ok':False,'error':f'{type(exc).__name__}: {exc}'}
        if world>1: dist.broadcast_object_list(message,src=0)
        if not message[0]['ok']: raise RuntimeError(message[0]['error'])
        if rank!=0: full=torch.empty(tuple(parameter.shape),dtype=parameter.dtype,device=device)
        if world>1: dist.broadcast(full,src=0)
        if isinstance(parameter,DTensor):
            shard=distribute_tensor(full,device_mesh=parameter.device_mesh,
                                    placements=parameter.placements,src_data_rank=None)
            parameter.copy_(shard)
            del shard
        else:
            parameter.copy_(full)
        del full
    restore_rotary_buffers(native_model,device)
