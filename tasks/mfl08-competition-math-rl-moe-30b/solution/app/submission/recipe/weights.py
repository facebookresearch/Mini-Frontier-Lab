"""vLLM worker extension for replacing attention weights between rollout batches."""
class DenseUpdate:
    def load_actor_attention(self, weights_path):
        import torch
        from safetensors import safe_open
        with torch.no_grad(), safe_open(weights_path, framework="pt", device="cpu") as src:
            loaded = self.get_model().load_weights((key, src.get_tensor(key)) for key in src.keys())
        torch.cuda.synchronize()
        return len(loaded)


def wait_for_release(devices, timeout=100):
    """Wait for CUDA allocations from the preceding sampler process to be released."""
    import subprocess
    import time

    indices = {int(item) for item in devices.split(",")}
    deadline = time.monotonic() + timeout
    while True:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        used = {int(k):int(v) for k, v in (line.split(",") for line in output.splitlines())}
        if all(used[i] < 2048 for i in indices):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Previous GPU allocations remain on {devices}: {used}")
        time.sleep(1)


def temper_snapshot(source, scaled, temperature):
    """Write a BF16 snapshot with the final RMSNorm scaled by 1/temperature."""
    import json
    import struct
    import subprocess

    import torch
    from safetensors import safe_open

    subprocess.run(["cp","--reflink=auto",str(source),str(scaled)],check=True)
    key="model.norm.weight"
    with safe_open(source,framework="pt",device="cpu") as handle:
        norm=(handle.get_tensor(key).float()/temperature).bfloat16().contiguous()
    with scaled.open("r+b") as stream:
        n=struct.unpack("<Q",stream.read(8))[0]
        info=json.loads(stream.read(n))[key]
        start,end=info["data_offsets"]
        values=memoryview(norm.view(torch.uint8).numpy())
        assert info["dtype"]=="BF16" and values.nbytes==end-start
        stream.seek(8+n+start)
        stream.write(values)


def load_for_sampling(llm,source,temperature):
    """Load the behavior actor, optionally tempering its final RMSNorm in BF16."""
    if temperature==1.0:
        return llm.collective_rpc("load_actor_attention",args=(str(source),))
    import tempfile
    from pathlib import Path

    source=Path(source)
    with tempfile.TemporaryDirectory(dir=source.parent,prefix=".sampling-") as work:
        scaled=Path(work)/"actor.safetensors"
        temper_snapshot(source,scaled,temperature)
        return llm.collective_rpc("load_actor_attention",args=(str(scaled),))
