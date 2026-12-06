"""Build an immutable serving projection without changing a training checkpoint.

Original CPU-only implementation. No tensor loading, network or provider imports.
The source may be a full checkpoint or the hash-bound selective filesystem export whose
distributed optimizer state remains on the original Volume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import struct
import time
import uuid

SCHEMA = "looped-qwen/serving-artifact/v1"
READY_SCHEMA = "looped-qwen/serving-artifact-ready/v1"
TOKENIZERS = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
CHECKPOINT_SCHEMAS = {"looped-qwen/checkpoint/v1", "looped-qwen/weights-checkpoint/v1"}
CHUNK = 8 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_time(deadline):
    if deadline is not None and (not math.isfinite(deadline) or time.time() >= deadline):
        raise TimeoutError("Serving packaging deadline reached; no complete artifact published")


def sha(path, deadline=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            check_time(deadline)
            block = stream.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def child(root, name):
    p = Path(name)
    require(isinstance(name, str) and name and not p.is_absolute() and ".." not in p.parts
            and str(p) == name and "\\" not in name, "Unsafe relative file path: " + str(name))
    out = Path(root)
    for part in p.parts:
        out /= part
        require(not out.is_symlink(), "Symlink in artifact path: " + str(out))
    return out


def files_in(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "Expected nonsymlink directory")
    found = set()
    for p in root.rglob("*"):
        require(not p.is_symlink(), "Symlink inside artifact")
        if p.is_file():
            found.add(str(p.relative_to(root)))
        else:
            require(p.is_dir(), "Nonregular file inside artifact")
    return found


def verify_file(path, record, deadline=None):
    """Re-read valid bytes when only metadata changes; never retry corruption."""
    import stat
    path = Path(path)
    require(isinstance(record, dict) and type(record.get("bytes")) is int and record["bytes"] >= 0
            and digest_ok(record.get("sha256")), "Invalid file inventory record")
    settle_deadline = settle_monotonic = initial_identity = None
    identity = lambda value: (value.st_dev, value.st_ino, value.st_mode)
    metadata = lambda value: (value.st_size, value.st_mtime_ns)
    for attempt in range(1, 4):
        effective_deadline = deadline if settle_deadline is None else settle_deadline
        check_time(effective_deadline)
        before = path.lstat()
        require(stat.S_ISREG(before.st_mode), "Missing, symbolic or nonregular file: " + str(path))
        if initial_identity is None:
            initial_identity = identity(before)
        require(identity(before) == initial_identity, "File identity changed between verification attempts: " + str(path))
        digest, size = hashlib.sha256(), 0
        with path.open("rb") as stream:
            require(identity(os.fstat(stream.fileno())) == identity(before),
                    "File identity changed before verification: " + str(path))
            while True:
                check_time(effective_deadline)
                if settle_monotonic is not None and time.monotonic() >= settle_monotonic:
                    raise TimeoutError("Metadata verification retry budget exhausted")
                block = stream.read(CHUNK)
                if not block:
                    break
                size += len(block); digest.update(block)
            require(identity(os.fstat(stream.fileno())) == identity(before),
                    "File identity changed during verification: " + str(path))
        # Count the entire stream on every attempt. A matching SHA alone cannot
        # excuse an incorrect expected length or a cached stat size.
        require(size == record["bytes"] and digest.hexdigest() == record["sha256"],
                "File size/SHA mismatch: " + str(path))
        after = path.lstat()
        require(stat.S_ISREG(after.st_mode) and identity(before) == identity(after),
                "File identity changed during verification: " + str(path))
        check_time(effective_deadline)
        if settle_monotonic is not None and time.monotonic() >= settle_monotonic:
            raise TimeoutError("Metadata verification retry budget exhausted")
        if metadata(before) == metadata(after):
            require(after.st_size == record["bytes"], "Stable file size differs from verified stream: " + str(path))
            if attempt > 1:
                print(json.dumps({"event":"metadata_stabilized", "verifier_version":"filesystem_metadata/v1",
                                  "path":str(path), "attempt":attempt, "full_size_sha_verified":True}, sort_keys=True), flush=True)
            return
        require(attempt < 3, "File metadata remained unstable after three full verifications: " + str(path))
        if settle_deadline is None:
            settle_deadline = time.time() + 60
            if deadline is not None:
                settle_deadline = min(settle_deadline, deadline)
            settle_monotonic = time.monotonic() + 60
        check_time(settle_deadline)
        remaining = min(settle_deadline-time.time(), settle_monotonic-time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Metadata verification retry budget exhausted")
        print(json.dumps({"event":"metadata_instability_retry", "verifier_version":"filesystem_metadata/v1",
                          "path":str(path), "attempt":attempt, "full_size_sha_verified":True,
                          "before":{"bytes":before.st_size,"mtime_ns":before.st_mtime_ns},
                          "after":{"bytes":after.st_size,"mtime_ns":after.st_mtime_ns},
                          "retry_deadline_epoch":settle_deadline}, sort_keys=True), flush=True)
        time.sleep(min(1, remaining))


def read_ref(ref, deadline=None, *, parse=True):
    require(isinstance(ref, dict) and digest_ok(ref.get("sha256")), "Expected a hash-bound file reference")
    path = Path(ref["path"])
    require(path.is_file() and not path.is_symlink() and sha(path, deadline) == ref["sha256"],
            "Reference SHA mismatch: " + str(path))
    return json.loads(path.read_bytes()) if parse else None


def records(rows):
    require(isinstance(rows, list), "Expected file inventory list")
    result = {}
    for row in rows:
        require(isinstance(row, dict) and row.get("path") not in result, "Duplicate inventory path")
        child(Path("."), row["path"])
        result[row["path"]] = {"bytes": row["bytes"], "sha256": row["sha256"]}
    return result


def verified_checkpoint(spec, deadline):
    ref = spec["checkpoint"]
    root = Path(ref["path"])
    if root.name == "CHECKPOINT.json":
        root = root.parent
    manifest = read_ref({"path": str(root / "CHECKPOINT.json"), "sha256": ref["sha256"]}, deadline)
    ready = json.loads(child(root, "READY.json").read_bytes())
    require(manifest.get("schema") in CHECKPOINT_SCHEMAS and ready.get("schema") == manifest["schema"]
            and ready.get("manifest_sha256") == ref["sha256"], "Checkpoint READY binding differs")
    inventory = manifest.get("files")
    require(isinstance(inventory, dict) and inventory, "Missing checkpoint inventory")
    expected = set(inventory) | {"CHECKPOINT.json", "READY.json"}
    present = files_in(root)
    require(present <= expected, "Undeclared checkpoint files")
    source_scope = {"kind": "full_checkpoint", "complete_resume_checkpoint_available": manifest.get("resumable") is True}
    if "export_receipt" in spec:
        receipt = read_ref(spec["export_receipt"], deadline)
        require(receipt.get("schema") == "qwen-packaging-selective-cpu-export/v1" and receipt.get("verified") is True,
                "Selective export did not verify")
        for key in ("core_export_verified", "full_inventory_source_quiescent", "full_source_listing_exact_before",
                    "full_source_listing_exact_after", "full_source_listing_unchanged"):
            require(receipt.get(key) is True, "Selective export proof missing: " + key)
        full = read_ref({"path": receipt["full_inventory_path"], "sha256": receipt["full_inventory_sha256"]}, deadline)
        selected = read_ref({"path": receipt["selected_inventory_path"], "sha256": receipt["selected_inventory_sha256"]}, deadline)
        core = read_ref({"path": receipt["core_export_receipt_path"], "sha256": receipt["core_export_receipt_sha256"]}, deadline)
        require(core.get("verified") is True and core.get("destination_readback_verified") is True
                and core.get("destination_listing_exact") is True, "Core CPU readback proof missing")
        full_rows, selected_rows = records(full["files"]), records(selected["files"])
        require(selected_rows == records(receipt["selected_files"]) == records(core["files"]), "Selected inventories differ")
        require(selected_rows == {k:v for k,v in full_rows.items() if "distributed" not in Path(k).parts[:-1]},
                "Selective export omitted something besides distributed state")
        destination = Path(receipt["destination"]).resolve()
        require(Path(core["destination"]).resolve() == destination and root.resolve().is_relative_to(destination),
                "Checkpoint is outside verified export destination")
        prefix = str(root.resolve().relative_to(destination))
        for name in expected:
            rel = str(Path(prefix) / name)
            require(rel in full_rows, "Checkpoint file absent from full Volume inventory: " + name)
            if name in inventory:
                require(full_rows[rel] == inventory[name], "Checkpoint and Volume inventories differ: " + name)
            if rel in selected_rows:
                require(name in present, "Selected checkpoint file missing: " + name)
                # The common checkpoint-inventory pass below rehashes payloads.
                # Only these two files sit outside that inventory.
                if name not in inventory:
                    verify_file(child(root, name), selected_rows[rel], deadline)
            else:
                require("distributed" in Path(name).parts[:-1] and name not in present,
                        "Unexpected absent/present distributed projection file")
        source_scope = {"kind": "verified_selective_cpu_export", "complete_resume_checkpoint_available": False,
                        "distributed_checkpoint_retained_on_volume": True,
                        "omitted_optimizer_bytes_reverified": False,
                        "export_receipt_sha256": spec["export_receipt"]["sha256"],
                        "full_volume_inventory_sha256": receipt["full_inventory_sha256"],
                        "selected_inventory_sha256": receipt["selected_inventory_sha256"],
                        "source_volume": receipt["source_volume"], "source_root": receipt["source_root"]}
    else:
        require(present == expected, "Full checkpoint has missing files; supply verified selective export receipt")
    for name in present & set(inventory):
        verify_file(child(root, name), inventory[name], deadline)
    return root, manifest, source_scope


def check_safetensors(root, index_name="model.safetensors.index.json", *, bf16=True):
    """Inspect only safetensors headers, never allocate or deserialize weights."""
    index = json.loads(child(root, index_name).read_bytes())
    mapping = index.get("weight_map")
    require(isinstance(mapping, dict) and mapping, "Empty safetensors weight map")
    found, total = {}, 0
    for filename in sorted(set(mapping.values())):
        require(Path(filename).name == filename and filename.startswith("model-") and filename.endswith(".safetensors"),
                "Unexpected native shard name")
        path = child(root, filename)
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            require(len(length_bytes) == 8, "Truncated safetensors header")
            length = struct.unpack("<Q", length_bytes)[0]
            require(2 <= length <= 64 << 20, "Invalid safetensors header length")
            header = json.loads(stream.read(length))
        ranges = []
        for key, row in header.items():
            if key == "__metadata__":
                continue
            require(key not in found and mapping.get(key) == filename, "Weight index/header keys differ")
            if bf16:
                require(row.get("dtype") == "BF16", "Native serving tensor is not BF16: " + key)
            shape, offsets = row.get("shape"), row.get("data_offsets")
            require(isinstance(shape, list) and all(type(x) is int and x >= 0 for x in shape)
                    and isinstance(offsets, list) and len(offsets) == 2 and all(type(x) is int for x in offsets),
                    "Invalid safetensors shape/offsets")
            start, end = offsets
            require(0 <= start <= end, "Invalid safetensors data range")
            if bf16:
                require(end - start == math.prod(shape) * 2, "BF16 shape/data size mismatch")
            ranges.append((start, end)); total += end - start; found[key] = filename
        end = 0
        for start, stop in sorted(ranges):
            require(start == end, "Safetensors payload has gaps or overlap")
            end = stop
        require(8 + length + end == path.stat().st_size, "Safetensors payload length differs")
    require(found == mapping and index.get("metadata", {}).get("total_size") == total, "Safetensors index coverage/size differs")
    return set(mapping.values()) | {index_name}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())


def copy_verified(source, destination, record, deadline, *, hardlink=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        os.link(source, destination)  # Never chmod or modify either linked inode.
    else:
        with Path(source).open("rb") as src, destination.open("xb") as dst:
            while True:
                check_time(deadline)
                block = src.read(CHUNK)
                if not block:
                    break
                dst.write(block)
            dst.flush(); os.fsync(dst.fileno())
    verify_file(destination, record, deadline)


def verify_artifact(path, expected_manifest_sha256, deadline_epoch=None):
    root = Path(path)
    manifest = read_ref({"path": str(root / "EXPORT_MANIFEST.json"), "sha256": expected_manifest_sha256}, deadline_epoch)
    ready = json.loads(child(root, "READY.json").read_bytes())
    require(manifest.get("schema") == SCHEMA and manifest.get("verified") is True and manifest.get("complete") is True,
            "Incomplete serving manifest")
    require(ready == {"schema": READY_SCHEMA, "verified": True, "manifest_sha256": expected_manifest_sha256},
            "Serving READY binding differs")
    require(files_in(root) == set(manifest["files"]) | {"EXPORT_MANIFEST.json", "READY.json"},
            "Serving artifact inventory differs")
    for name, record in manifest["files"].items():
        verify_file(child(root, name), record, deadline_epoch)
    base = json.loads(child(root, "provenance/BASE_CONFIG.json").read_bytes())
    require(json.loads(child(root, "config.json").read_bytes()) == {**base, "torch_dtype": "bfloat16"},
            "Serving config is not pinned base plus torch_dtype")
    pin = json.loads(child(root, "provenance/BASE_PIN.json").read_bytes())
    pins = {r["path"]: {"bytes": r["size"], "sha256": r["sha256"]} for r in pin["files"]}
    for name in TOKENIZERS:
        require(manifest["files"][name] == pins[name], "Tokenizer differs from pinned bytes")
    check_safetensors(root)
    check_time(deadline_epoch)
    return manifest


def package_checkpoint(spec, output, deadline_epoch):
    check_time(deadline_epoch)
    require(type(deadline_epoch) in (float, int) and 0 < deadline_epoch-time.time() <= 12*3600,
            "CPU deadline must be finite and within twelve hours")
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "Serving destination is immutable and already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    root, checkpoint, source_scope = verified_checkpoint(spec, deadline_epoch)
    require(not output.resolve().is_relative_to(root.resolve()), "Serving output cannot be inside the training checkpoint")
    binding = checkpoint["binding"]
    pin = read_ref(spec["base_pin"], deadline_epoch)
    stage = read_ref(spec["base_stage_receipt"], deadline_epoch)
    require(pin.get("schema") == "rsi.model_pin/v1" and stage.get("schema") == "rsi.model_stage/v1"
            and stage.get("verified") is True, "Pinned base/staging schema differs")
    require(binding["model_id"] == stage["model_id"] == pin["repo"]
            and binding["model_revision"] == stage["revision"] == pin["revision"]
            and binding["base_manifest_sha256"] == spec["base_stage_receipt"]["sha256"]
            and stage["pin_sha256"] == spec["base_pin"]["sha256"], "Base pin/checkpoint/staging binding differs")
    pinfiles = {r["path"]: {"bytes": r["size"], "sha256": r["sha256"]} for r in pin["files"]}
    assets = Path(spec["base_assets_dir"])
    for name in ("config.json",) + TOKENIZERS:
        require(stage["files"].get(name) == pinfiles.get(name) and name in pinfiles, "Base staging/pin file differs")
        verify_file(child(assets, name), pinfiles[name], deadline_epoch)
    base_config = json.loads(child(assets, "config.json").read_bytes())
    view = read_ref(spec["view_manifest"], deadline_epoch)
    pool = read_ref(spec["pool_manifest"], deadline_epoch)
    read_ref(spec["split_manifest"], deadline_epoch, parse=False)
    require(view.get("schema") == "looped-qwen-pool-view/v1" and view.get("complete") is True
            and view["model_id"] == pin["repo"] and view["model_revision"] == pin["revision"]
            and binding["view_sha256"] == spec["view_manifest"]["sha256"], "Checkpoint/view binding differs")
    require(view["source_binding"]["prepared_manifest_sha256"] == spec["pool_manifest"]["sha256"]
            and pool["files"]["FROZEN_SPLIT.jsonl"]["sha256"] == spec["split_manifest"]["sha256"],
            "Pool/split/view binding differs")
    for name, record in view["files"].items():
        require(name in ("train.jsonl", "dev_nll.jsonl"), "Unexpected view file")
        verify_file(child(Path(spec["view_manifest"]["path"]).parent, name), record, deadline_epoch)
    freeze = read_ref(spec["source_freeze"], deadline_epoch)
    source_root = Path(spec["source_freeze"]["root"])
    sources = freeze["production_sources"]
    require("training/train.py" in sources, "Trainer missing from source freeze")
    for name, record in sources.items():
        verify_file(child(source_root, name), record, deadline_epoch)
        require(binding["code_sha256"].get(name) == record["sha256"], "Checkpoint did not use frozen source: " + name)
    hf = child(root, "hf")
    native_files = check_safetensors(hf)
    loop = binding["recipe"].get("loop")
    require(loop in ("on", "off"), "Unknown loop recipe")
    loop_files = {n[3:] for n in checkpoint["files"] if n.startswith("hf/loop/") or n == "hf/loop_config.json"}
    structure = None
    if loop == "on":
        require(loop_files and "loop_config.json" in loop_files and "structure" in spec, "Loop metadata/weights missing")
        structure = read_ref(spec["structure"], deadline_epoch)
        config = json.loads(child(hf, "loop_config.json").read_bytes())
        n, a, b = base_config["num_hidden_layers"], config["band_start"], config["band_end"]
        deep = {"prefix": [0, b], "loop": [a, b]}
        if b < n:
            deep["suffix"] = [b, n]
        require(0 <= a < b <= n and config["max_depth"] == 2
                and structure.get("schema") == "looped_qwen_base.arch/v1"
                and structure.get("base") == view["model_alias"]
                and structure.get("depths") == {"1": {"prefix": [0, n]}, "2": deep},
                "Declared structure differs from trained loop band")
        check_safetensors(child(hf, "loop"), bf16=False)
        require("model/looped_qwen/__init__.py" in sources and "model/looped_qwen/model.py" in sources,
                "Frozen model-class package is missing")
    else:
        require(not loop_files and "structure" not in spec, "No-loop checkpoint contains loop artifacts")
    mode = spec.get("weight_mode", "copy")
    require(mode in ("copy", "hardlink"), "Unknown weight publication mode")
    claim = output.with_name("." + output.name + ".claim")
    staging = output.with_name("." + output.name + ".incomplete-" + uuid.uuid4().hex)
    with claim.open("x"):
        pass
    try:
        staging.mkdir()
        for name in sorted(native_files | loop_files):
            copy_verified(child(hf, name), child(staging, name), checkpoint["files"]["hf/" + name],
                          deadline_epoch, hardlink=mode == "hardlink" and name.endswith(".safetensors"))
        for name in TOKENIZERS:
            copy_verified(child(assets, name), child(staging, name), pinfiles[name], deadline_epoch)
        write_json(child(staging, "config.json"), {**base_config, "torch_dtype": "bfloat16"})
        provenance = {"BASE_PIN.json": spec["base_pin"], "BASE_STAGE_RECEIPT.json": spec["base_stage_receipt"],
                      "VIEW_MANIFEST.json": spec["view_manifest"], "POOL_MANIFEST.json": spec["pool_manifest"],
                      "FROZEN_SPLIT.jsonl": spec["split_manifest"], "SOURCE_FREEZE.json": spec["source_freeze"],
                      "CHECKPOINT.json": {"path": str(root / "CHECKPOINT.json"), "sha256": spec["checkpoint"]["sha256"]},
                      "BASE_CONFIG.json": {"path": str(assets / "config.json"), "sha256": pinfiles["config.json"]["sha256"]}}
        for name, ref in provenance.items():
            copy_verified(Path(ref["path"]), child(staging, "provenance/" + name),
                          {"bytes": Path(ref["path"]).stat().st_size, "sha256": ref["sha256"]}, deadline_epoch)
        if loop == "on":
            copy_verified(Path(spec["structure"]["path"]), child(staging, "DECLARED_STRUCTURE.json"),
                          {"bytes": Path(spec["structure"]["path"]).stat().st_size, "sha256": spec["structure"]["sha256"]}, deadline_epoch)
            for name, record in sources.items():
                if name.startswith("model/looped_qwen/"):
                    copy_verified(child(source_root, name), child(staging, name.removeprefix("model/")), record, deadline_epoch)
        progress = checkpoint["progress"]
        cursor, clock = progress["cursor"], progress["clock"]
        elapsed = checkpoint["finished_unix"] - clock["start_epoch"]
        require(math.isfinite(elapsed) and elapsed >= 0 and type(cursor["epoch"]) is int
                and type(cursor["optimizer_steps"]) is int, "Invalid checkpoint training clock/cursor")
        inventory = {name: {"bytes": child(staging, name).stat().st_size, "sha256": sha(child(staging, name), deadline_epoch)}
                     for name in sorted(files_in(staging))}
        manifest = {"schema": SCHEMA, "verified": True, "complete": True, "files": inventory,
                    "checkpoint_manifest_sha256": spec["checkpoint"]["sha256"], "checkpoint_source_scope": source_scope,
                    "base_pin": {"repo": pin["repo"], "revision": pin["revision"], "pin_sha256": spec["base_pin"]["sha256"]},
                    "base_stage_receipt_sha256": spec["base_stage_receipt"]["sha256"],
                    "view_manifest_sha256": spec["view_manifest"]["sha256"], "pool_manifest_sha256": spec["pool_manifest"]["sha256"],
                    "split_manifest_sha256": spec["split_manifest"]["sha256"], "source_freeze_sha256": spec["source_freeze"]["sha256"],
                    "trainer_source_sha256": sources["training/train.py"]["sha256"], "split_files": view["files"],
                    "epoch": cursor["epoch"], "epoch_semantics": "completed epochs; cursor.batch_index is progress in next epoch",
                    "update_step": cursor["optimizer_steps"], "training_cursor": cursor,
                    "wall_clock_since_run_started_seconds": elapsed, "wall_clock_basis": "checkpoint.finished_unix - progress.clock.start_epoch",
                    "feasibility_only": progress.get("feasibility_only", False), "complete_pool": view.get("complete_pool"),
                    "loop": loop, "model_class": "looped_qwen.LoopedQwen" if loop == "on" else base_config.get("architectures"),
                    "declared_structure_sha256": spec["structure"]["sha256"] if loop == "on" else None,
                    "config_policy": "pinned base JSON object with only torch_dtype set to bfloat16",
                    "tokenizer_policy": "four required tokenizer files byte-identical to base pin",
                    "weight_mode": mode, "training_checkpoint_mutated": False, "resumable": False,
                    "packaging_source_sha256": sha(__file__, deadline_epoch), "new_gpu_nodes": 0, "new_cpu_sandboxes": 0}
        write_json(staging / "EXPORT_MANIFEST.json", manifest)
        digest = sha(staging / "EXPORT_MANIFEST.json", deadline_epoch)
        write_json(staging / "READY.json", {"schema": READY_SCHEMA, "verified": True, "manifest_sha256": digest})
        verify_artifact(staging, digest, deadline_epoch)
        require(not output.exists(), "Serving destination appeared during packaging")
        check_time(deadline_epoch)
        os.rename(staging, output)
        return {"verified": True, "complete": True, "artifact_path": str(output),
                "manifest_path": str(output / "EXPORT_MANIFEST.json"), "manifest_sha256": digest,
                "checkpoint_manifest_sha256": spec["checkpoint"]["sha256"]}
    finally:
        claim.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    check_time(args.deadline_epoch)
    def expired(_signum, _frame):
        raise TimeoutError("CPU serving packaging hard deadline reached")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(.001, args.deadline_epoch-time.time()))
    try:
        result = package_checkpoint(json.loads(Path(args.spec).read_bytes()), args.output, args.deadline_epoch)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
