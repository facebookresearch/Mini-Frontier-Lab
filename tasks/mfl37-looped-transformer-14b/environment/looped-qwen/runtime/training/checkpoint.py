"""Original sharded checkpoints and bounded-memory Hugging Face exports.

All distributed ranks call save/load/export in the same order.  A checkpoint is
published only after closed files have been read back and hashed.  This module
does not allocate resources or claim remote-Volume durability: the finite owner
must commit/replicate that filesystem separately.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import uuid
from typing import Any, Mapping

import torch
import torch.distributed as dist


SCHEMA = "looped-qwen/checkpoint/v1"
WEIGHTS_SCHEMA = "looped-qwen/weights-checkpoint/v1"
# A separately created all-rank Gloo group keeps filesystem waits away from
# NCCL's much shorter tensor-operation watchdog.  The trainer owns its timeout.
_CONTROL_GROUP = None
CONFIG_FILES = (
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "chat_template.jinja",
)


def rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def set_control_group(group) -> None:
    """Set the all-rank Gloo group for file-I/O coordination and DCP metadata.

    Call on every rank before checkpoint operations.  The caller creates this
    group with a finite timeout bounded by the original run deadline.  Passing
    None restores the default group (also preserving single-process CPU use).
    Tensor state-dict and DTensor gathers keep their existing process groups.
    """
    global _CONTROL_GROUP
    if group is not None:
        if not dist.is_initialized():
            raise RuntimeError("A control group requires an initialized process group")
        if dist.get_backend(group) != "gloo":
            raise ValueError("Checkpoint control group must use Gloo")
        if dist.get_world_size(group) != dist.get_world_size():
            raise ValueError("Checkpoint control group must include every training rank")
    _CONTROL_GROUP = group


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_file(path: str | Path, *, deadline_unix: float | None = None) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            if deadline_unix is not None:
                _require_time(deadline_unix)
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    encoded = canonical(value) + b"\n"
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with tmp.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _root_call(function):
    """Forward small control results or write failures to every rank."""
    rank, world = rank_world()
    message = [None]
    if rank == 0:
        try:
            message[0] = {"ok": True, "value": function()}
        except Exception as exc:
            message[0] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if world > 1:
        dist.broadcast_object_list(message, src=0, group=_CONTROL_GROUP)
    if not message[0]["ok"]:
        raise RuntimeError(message[0]["error"])
    return message[0]["value"]


def _check_deadline(deadline_unix: float | None) -> None:
    if deadline_unix is not None:
        _root_call(lambda: _require_time(deadline_unix))


def _require_time(deadline: float) -> None:
    if time.time() >= deadline:
        raise TimeoutError("Checkpoint/export deadline reached; no ready artifact published")


def _assert_rank_agreement(value: Any) -> None:
    _, world = rank_world()
    digest = hashlib.sha256(canonical(value)).hexdigest()
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, digest, group=_CONTROL_GROUP)
        if len(set(gathered)) != 1:
            raise ValueError("Checkpoint metadata or tensor order differs across ranks")


def _all_rank_call(function):
    """Join independent rank writes without stranding peers at a later barrier."""
    _, world = rank_world()
    value, error = None, None
    try:
        value = function()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if world > 1:
        errors = [None] * world
        dist.all_gather_object(errors, error, group=_CONTROL_GROUP)
    if any(e is not None for e in errors):
        raise RuntimeError("Per-rank checkpoint operation failed: " + str(next(e for e in errors if e)))
    return value


def initialize_adam_state(optimizer: torch.optim.Optimizer) -> None:
    """Create zero moments without the implicit step performed by DCP helpers.

    This deliberately supports the full-Adam recipes used here.  The serialized
    scalar step stays zero until an actual optimizer update.  Existing per-tensor
    state is never reset.  DTensor zeros_like preserves the parameter's shard.
    """
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise TypeError("Checkpoint initialization currently supports Adam/AdamW only")
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if not parameter.requires_grad or optimizer.state.get(parameter):
                continue
            state = optimizer.state[parameter]
            step_device = parameter.device if group.get("capturable") or group.get("fused") else "cpu"
            state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
            state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
            if group.get("amsgrad", False):
                state["max_exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)


def _rng_state() -> dict[str, Any]:
    state = {"torch_cpu": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        # One process owns one device.  get_rng_state_all() would initialize
        # contexts on the other visible GPUs and steal memory from their ranks.
        state["torch_cuda_current"] = torch.cuda.get_rng_state(torch.cuda.current_device())
    try:
        import numpy as np
        algo, keys, position, gaussian, cached = np.random.get_state()
        state["numpy"] = {"algorithm": algo, "keys": keys.tolist(), "position": position,
                          "has_gauss": gaussian, "cached_gaussian": cached}
    except ImportError:
        pass
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    if "torch_cuda_current" in state:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG checkpoint cannot be restored without CUDA")
        torch.cuda.set_rng_state(state["torch_cuda_current"], device=torch.cuda.current_device())
    if "numpy" in state:
        import numpy as np
        n = state["numpy"]
        np.random.set_state((n["algorithm"], np.array(n["keys"], dtype="uint32"),
                             n["position"], n["has_gauss"], n["cached_gaussian"]))


def _local_file_inventory(root: Path, *, deadline_unix: float | None = None) -> dict[str, dict[str, Any]]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Checkpoint directory contains a symbolic link")
        if path.is_file():
            stat = path.stat()
            digest = sha256_file(path, deadline_unix=deadline_unix)  # fresh readback after writers closed
            after = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Checkpoint file changed during readback")
            files[str(path.relative_to(root))] = {"bytes": stat.st_size, "sha256": digest}
    return files


def _safe_child(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Invalid checkpoint relative path")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Symbolic links are not accepted inside a checkpoint")
    if root.resolve() not in path.resolve().parents:
        raise ValueError("Checkpoint file leaves its root")
    return path


def verify_checkpoint(path: str | Path, *, expected_binding: Mapping[str, Any],
                      expected_manifest_sha256: str | None = None,
                      expected_world_size: int | None = None,
                      expected_schema: str = SCHEMA) -> dict[str, Any]:
    """Pure file verification; it never imports a model or deserializes tensors."""
    root = Path(path)
    ready_path, manifest_path = root / "READY.json", root / "CHECKPOINT.json"
    ready = json.loads(ready_path.read_text())
    if ready.get("schema") != expected_schema:
        raise ValueError("Checkpoint ready schema differs from the required checkpoint kind")
    digest = sha256_file(manifest_path)
    if ready.get("manifest_sha256") != digest:
        raise ValueError("Checkpoint ready marker does not bind the manifest")
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("Checkpoint manifest SHA256 differs from requested resume")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != expected_schema or manifest.get("binding") != dict(expected_binding):
        raise ValueError("Checkpoint model/data/recipe binding differs")
    if expected_world_size is not None and manifest.get("world_size") != expected_world_size:
        raise ValueError("Checkpoint world size differs; cross-world resume is not this recipe")
    inventory = manifest.get("files")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Checkpoint inventory is missing")
    declared = set(inventory) | {"READY.json", "CHECKPOINT.json"}
    observed = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if declared != observed:
        raise ValueError("Checkpoint contains missing or undeclared files")
    for name, record in inventory.items():
        file = _safe_child(root, name)
        if not file.is_file() or file.stat().st_size != record["bytes"] or sha256_file(file) != record["sha256"]:
            raise ValueError("Checkpoint hash/readback mismatch: " + name)
    return manifest


def verify_weights_checkpoint(path: str | Path, *, expected_binding: Mapping[str, Any],
                               expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    manifest = verify_checkpoint(path, expected_binding=expected_binding,
                                 expected_manifest_sha256=expected_manifest_sha256,
                                 expected_schema=WEIGHTS_SCHEMA)
    if manifest.get("resumable") is not False:
        raise ValueError("Weights-only checkpoint must explicitly be non-resumable")
    return manifest


def _full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    # DTensor.full_tensor is collective.  Calling it for only rank zero deadlocks.
    if hasattr(tensor, "full_tensor"):
        return tensor.full_tensor()
    return tensor


def _write_safetensor_state(state: Mapping[str, torch.Tensor], output: Path, *,
                            max_shard_bytes: int, dtype: torch.dtype | None,
                            deadline_unix: float | None) -> dict[str, Any]:
    """Collect one parameter at a time; only rank zero retains CPU export data."""
    from safetensors.torch import save_file

    rank, _ = rank_world()
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    keys = sorted(state)
    _assert_rank_agreement([(k, list(state[k].shape), str(state[k].dtype)) for k in keys])
    _root_call(lambda: output.mkdir(parents=True, exist_ok=False))
    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    records: list[dict[str, Any]] = []

    def flush():
        nonlocal pending, pending_bytes
        if rank == 0 and pending:
            filename = f"part-{len(records)+1:05d}.safetensors"
            file = output / filename
            save_file(pending, str(file), metadata={"format": "pt"})
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
            records.append({"temporary": filename, "keys": sorted(pending), "tensor_bytes": pending_bytes})
            pending, pending_bytes = {}, 0

    for name in keys:
        _check_deadline(deadline_unix)
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("HF export only accepts tensor model state")
        # All ranks participate in each gather.  CPU conversion frees the gathered
        # accelerator tensor before gathering the next parameter.
        full = _full_tensor(tensor.detach())
        error = None
        if rank == 0:
            try:
                export_dtype = dtype if dtype is not None and full.is_floating_point() else full.dtype
                size = full.numel() * torch.empty((), dtype=export_dtype).element_size()
                if pending and pending_bytes + size > max_shard_bytes:
                    flush()
                pending[name] = full.to(device="cpu", dtype=export_dtype, copy=True).contiguous()
                pending_bytes += size
                if pending_bytes >= max_shard_bytes:
                    flush()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        del full
        _root_call(lambda: (_raise(error) if error else None))
    _root_call(flush)

    def finish():
        mapping, total = {}, 0
        count = len(records)
        for i, item in enumerate(records, 1):
            filename = f"model-{i:05d}-of-{count:05d}.safetensors"
            os.rename(output / item["temporary"], output / filename)
            mapping.update({name: filename for name in item["keys"]})
            total += item["tensor_bytes"]
        index = {"metadata": {"total_size": total}, "weight_map": mapping}
        _atomic_json(output / "model.safetensors.index.json", index)
        return {"tensor_count": len(mapping), "tensor_bytes": total, "shards": count,
                "shard_size_limit": max_shard_bytes,
                "oversize_single_tensor_allowed": True}
    return _root_call(finish)


def _raise(message: str):
    raise RuntimeError(message)


def export_hf_checkpoint(path: str | Path, hf_model: torch.nn.Module, *,
                         tokenizer_dir: str | Path | None = None,
                         max_shard_bytes: int = 2 << 30,
                         dtype: torch.dtype = torch.bfloat16,
                         extra_state: Mapping[str, torch.Tensor] | None = None,
                         extra_dtype: torch.dtype | None = None,
                         extra_json: Mapping[str, Any] | None = None,
                         deadline_unix: float | None = None) -> dict[str, Any]:
    """Export native HF weights plus optional separate loop-module artifacts.

    Native keys and configuration come from hf_model, normally wrapper.base_model.
    Extra learned tensors are saved under loop/ and never inserted into the stock
    HF index.  This routine expects an absent destination (checkpoint staging is
    responsible for atomic publication).
    """
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions

    output = Path(path)
    _check_deadline(deadline_unix)
    state = get_model_state_dict(hf_model, options=StateDictOptions(full_state_dict=False, cpu_offload=False))
    result = _write_safetensor_state(state, output, max_shard_bytes=max_shard_bytes,
                                    dtype=dtype, deadline_unix=deadline_unix)
    del state

    def configuration():
        if tokenizer_dir is not None:
            source = Path(tokenizer_dir)
            for name in CONFIG_FILES:
                src = source / name
                if src.is_file():
                    shutil.copyfile(src, output / name)
        config = getattr(hf_model, "config", None)
        if config is not None:
            values = config.to_dict() if hasattr(config, "to_dict") else dict(config)
            values["torch_dtype"] = str(dtype).removeprefix("torch.")
            values["dtype"] = str(dtype).removeprefix("torch.")
            _atomic_json(output / "config.json", values)
        if not (output / "config.json").is_file():
            raise ValueError("HF export requires native model config or tokenizer_dir/config.json")
        for name, value in (extra_json or {}).items():
            if Path(name).name != name or name in CONFIG_FILES or not name.endswith(".json"):
                raise ValueError("Invalid extra JSON filename")
            _atomic_json(output / name, value)
    _root_call(configuration)
    if extra_state:
        result["loop"] = _write_safetensor_state(extra_state, output / "loop", max_shard_bytes=max_shard_bytes,
                                                dtype=extra_dtype, deadline_unix=deadline_unix)
    return result


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    binding: Mapping[str, Any], progress: Mapping[str, Any], *,
                    scheduler_state: Mapping[str, Any] | None = None,
                    export_hf: bool = True, hf_model: torch.nn.Module | None = None,
                    tokenizer_dir: str | Path | None = None,
                    max_shard_bytes: int = 2 << 30,
                    extra_state: Mapping[str, torch.Tensor] | None = None,
                    extra_dtype: torch.dtype | None = None,
                    extra_json: Mapping[str, Any] | None = None,
                    export_dtype: torch.dtype = torch.bfloat16,
                    deadline_unix: float | None = None) -> dict[str, Any]:
    """Save model, Adam, per-rank RNG and cursor; epoch paths are immutable."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, StateDictOptions

    rank, world = rank_world()
    final = Path(path)
    _assert_rank_agreement({"binding": binding, "progress": progress, "scheduler": scheduler_state,
                            "path": str(final), "world_size": world})
    _check_deadline(deadline_unix)

    def prepare():
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError("Checkpoint path is immutable: " + str(final))
        claim = final.with_name("." + final.name + ".claim")
        fd = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        staging = final.with_name("." + final.name + ".incomplete-" + uuid.uuid4().hex)
        try:
            staging.mkdir()
        except BaseException:
            claim.unlink()
            raise
        return {"staging": str(staging), "claim": str(claim)}

    paths = _root_call(prepare)
    staging, claim = Path(paths["staging"]), Path(paths["claim"])
    started = time.time()
    try:
        _all_rank_call(lambda: initialize_adam_state(optimizer))
        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        model_state, optim_state = get_state_dict(model, optimizer, options=options)
        dcp.save({"model": model_state, "optimizer": optim_state},
                 checkpoint_id=staging / "distributed", process_group=_CONTROL_GROUP)
        del model_state, optim_state
        # Each rank writes only its own RNG file; DCP owns synchronization for its
        # files, and this barrier joins the independent RNG writes.
        _all_rank_call(lambda: torch.save(_rng_state(), staging / f"rng-rank-{rank:05d}.pt"))
        _root_call(lambda: _atomic_json(staging / "PROGRESS.json",
                                        {"progress": dict(progress), "scheduler": dict(scheduler_state or {})}))
        exported = None
        if export_hf:
            exported = export_hf_checkpoint(staging / "hf", hf_model if hf_model is not None else model,
                                             tokenizer_dir=tokenizer_dir, max_shard_bytes=max_shard_bytes,
                                             dtype=export_dtype, extra_state=extra_state,
                                             extra_dtype=extra_dtype,
                                             extra_json=extra_json, deadline_unix=deadline_unix)
        _check_deadline(deadline_unix)

        def publish():
            files = _local_file_inventory(staging, deadline_unix=deadline_unix)
            if deadline_unix is not None:
                _require_time(deadline_unix)
            manifest = {"schema": SCHEMA, "binding": dict(binding), "world_size": world,
                        "progress": dict(progress), "files": files, "export": exported,
                        "started_unix": started, "finished_unix": time.time(),
                        "local_readback_hashed": True, "remote_volume_commit_verified": False,
                        "immutable": True, "resumable": True}
            _atomic_json(staging / "CHECKPOINT.json", manifest)
            digest = sha256_file(staging / "CHECKPOINT.json")
            _atomic_json(staging / "READY.json", {"schema": SCHEMA, "manifest_sha256": digest})
            if final.exists():
                raise FileExistsError("Checkpoint target appeared during save")
            os.rename(staging, final)
            claim.unlink()
            return {"path": str(final), "manifest_sha256": digest, "world_size": world,
                    "progress": dict(progress), "export": exported, "files": len(files),
                    "bytes": sum(item["bytes"] for item in files.values()),
                    "elapsed_seconds": time.time() - started}
        return _root_call(publish)
    except BaseException:
        # Keep the incomplete directory for diagnosis; never advertise it as a
        # usable checkpoint or erase a previously completed epoch.
        if rank == 0 and claim.exists():
            claim.unlink()
        raise


def save_weights_checkpoint(path: str | Path, hf_model: torch.nn.Module,
                             binding: Mapping[str, Any], progress: Mapping[str, Any], *,
                             tokenizer_dir: str | Path | None = None,
                             extra_state: Mapping[str, torch.Tensor] | None = None,
                             extra_json: Mapping[str, Any] | None = None,
                             max_shard_bytes: int = 2 << 30,
                             export_dtype: torch.dtype = torch.bfloat16,
                             extra_dtype: torch.dtype | None = None,
                             deadline_unix: float | None = None) -> dict[str, Any]:
    """Publish an immutable, serving-only epoch checkpoint, without Adam/RNG.

    It has a separate schema and resumable=false.  load_checkpoint rejects it;
    choosing this mode is a deliberate durability/cost tradeoff by the trainer.
    """
    rank, world = rank_world()
    final = Path(path)
    _assert_rank_agreement({"binding": binding, "progress": progress,
                            "path": str(final), "world_size": world})
    _check_deadline(deadline_unix)

    def prepare():
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError("Checkpoint path is immutable: " + str(final))
        claim = final.with_name("." + final.name + ".claim")
        fd = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        staging = final.with_name("." + final.name + ".incomplete-" + uuid.uuid4().hex)
        try:
            staging.mkdir()
        except BaseException:
            claim.unlink()
            raise
        return {"staging": str(staging), "claim": str(claim)}

    paths = _root_call(prepare)
    staging, claim = Path(paths["staging"]), Path(paths["claim"])
    started = time.time()
    try:
        exported = export_hf_checkpoint(staging / "hf", hf_model, tokenizer_dir=tokenizer_dir,
                                         extra_state=extra_state, extra_json=extra_json,
                                         max_shard_bytes=max_shard_bytes, dtype=export_dtype,
                                         extra_dtype=extra_dtype, deadline_unix=deadline_unix)
        _root_call(lambda: _atomic_json(staging / "PROGRESS.json", {"progress": dict(progress)}))
        _check_deadline(deadline_unix)

        def publish():
            files = _local_file_inventory(staging, deadline_unix=deadline_unix)
            if deadline_unix is not None:
                _require_time(deadline_unix)
            manifest = {"schema": WEIGHTS_SCHEMA, "binding": dict(binding), "world_size": world,
                        "progress": dict(progress), "files": files, "export": exported,
                        "started_unix": started, "finished_unix": time.time(),
                        "local_readback_hashed": True, "remote_volume_commit_verified": False,
                        "immutable": True, "resumable": False,
                        "omitted_state": ["optimizer", "scheduler", "RNG", "FP32 master parameters"]}
            _atomic_json(staging / "CHECKPOINT.json", manifest)
            digest = sha256_file(staging / "CHECKPOINT.json")
            _atomic_json(staging / "READY.json", {"schema": WEIGHTS_SCHEMA, "manifest_sha256": digest})
            if final.exists():
                raise FileExistsError("Checkpoint target appeared during save")
            os.rename(staging, final)
            claim.unlink()
            return {"path": str(final), "manifest_sha256": digest, "world_size": world,
                    "progress": dict(progress), "export": exported, "files": len(files),
                    "bytes": sum(item["bytes"] for item in files.values()),
                    "elapsed_seconds": time.time() - started, "resumable": False}
        return _root_call(publish)
    except BaseException:
        if rank == 0 and claim.exists():
            claim.unlink()
        raise


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    expected_binding: Mapping[str, Any], *,
                    expected_manifest_sha256: str | None = None,
                    restore_rng: bool = True) -> dict[str, Any]:
    """Restore only a fully verified checkpoint with the same model/data/recipe."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, StateDictOptions

    rank, world = rank_world()
    root = Path(path)
    manifest = _root_call(lambda: verify_checkpoint(root, expected_binding=expected_binding,
                                                    expected_manifest_sha256=expected_manifest_sha256,
                                                    expected_world_size=world))
    _all_rank_call(lambda: initialize_adam_state(optimizer))
    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    model_state, optim_state = get_state_dict(model, optimizer, options=options)
    state = {"model": model_state, "optimizer": optim_state}
    dcp.load(state, checkpoint_id=root / "distributed", process_group=_CONTROL_GROUP)
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"], options=options)
    if restore_rng:
        _all_rank_call(lambda: _restore_rng(torch.load(root / f"rng-rank-{rank:05d}.pt", map_location="cpu", weights_only=True)))
    progress = json.loads((root / "PROGRESS.json").read_text())
    if progress["progress"] != manifest["progress"]:
        raise ValueError("Progress payload differs from manifest")
    return {**progress, "manifest_sha256": sha256_file(root / "CHECKPOINT.json"),
            "checkpoint_elapsed_seconds": max(0.0, manifest["finished_unix"] - manifest["started_unix"])}
