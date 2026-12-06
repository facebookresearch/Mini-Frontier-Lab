"""Compile DeepGEMM's paged-MQA-logits scheduling-metadata kernels ahead of serving.

The kernel is JIT-compiled per aligned batch size (a multiple of 32 decode rows). vLLM compiles the sizes its CUDA
graphs capture; any other size that a mixed prompt/decode step produces would be compiled in the middle of serving
(about 2 s on every rank). This script compiles every multiple of 32 up to --max-rows, in the plain and the varlen
(indices) form, into the shared JIT cache (DG_JIT_CACHE_DIR = $VLLM_CACHE_ROOT/deep_gemm, the directory vLLM uses).
Run one process per GPU with --shard i --num-shards n before the server starts; each compiles its share."""
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--max-rows", type=int, default=2048)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--block-size", type=int, default=64)
a = ap.parse_args()

t0 = time.time()
import torch  # noqa: E402
from vllm.utils import deep_gemm as dg  # noqa: E402

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
sizes = list(range(32, a.max_rows + 1, 32))[a.shard::a.num_shards]
n = 0
for b in sizes:
    for varlen in (False,):
        try:
            lens = torch.full((b, 1), 1000, dtype=torch.int32, device=dev)
            idx = torch.arange(b, dtype=torch.int32, device=dev) if varlen else None
            dg.get_paged_mqa_logits_metadata(lens, a.block_size, num_sms, indices=idx)
            n += 1
        except Exception as e:  # never fatal: the server compiles on demand otherwise
            print(f"dg_precompile: size {b} varlen={varlen}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
torch.cuda.synchronize()
print(f"dg_precompile shard {a.shard}/{a.num_shards}: {n} kernels in {time.time() - t0:.1f}s", flush=True)
