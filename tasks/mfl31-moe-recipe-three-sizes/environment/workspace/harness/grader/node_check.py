"""Node checks before any training time is spent: GPU inventory and a sustained all-GPU matmul burn.

A JAX all-GPU burn: one heat-throttled GPU can slow a whole data-parallel run severalfold while a basic GPU check
passes. Fails any GPU below `min_frac` of the median.
Run as its own process before training so its GPU memory is released.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

FAULTY_UUIDS = {"GPU-d858570f-a482-8479-cd25-2f9e77bc99e0", "d858570f-a482-8479-cd25-2f9e77bc99e0"}


def inventory() -> list[dict]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        idx, name, uuid, drv, mem, used = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "name": name, "uuid": uuid, "driver": drv, "mem_mib": int(mem),
                     "used_mib": int(used)})
    return rows


def burn(seconds: float = 45.0, n: int = 8192) -> dict:
    import jax
    import jax.numpy as jnp

    devs = jax.local_devices()
    res: dict[int, float] = {}

    def work(i, d):
        k = jax.random.PRNGKey(i)
        a = jax.device_put(jax.random.normal(k, (n, n), dtype=jnp.bfloat16), d)
        b = jax.device_put(jax.random.normal(jax.random.split(k)[0], (n, n), dtype=jnp.bfloat16), d)
        f = jax.jit(lambda x, y: (x @ y) * 1e-3 + x)
        x = f(a, b).block_until_ready()
        cnt, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for _ in range(10):
                x = f(x, b)
            x.block_until_ready()
            cnt += 10
        res[i] = 2 * n**3 * cnt / (time.perf_counter() - t0) / 1e12

    threads = [threading.Thread(target=work, args=(i, d)) for i, d in enumerate(devs)]
    [t.start() for t in threads]
    time.sleep(seconds * 0.8)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,clocks.sm,temperature.gpu,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
    [t.join() for t in threads]
    vals = sorted(res.values())
    med = vals[len(vals) // 2]
    return {"tflops": {k: round(v, 1) for k, v in sorted(res.items())}, "median": round(med, 1), "smi_during": smi}


def solo(indices: list[int], seconds: float = 15.0, n: int = 8192) -> dict[int, float]:
    """Burn each listed GPU alone, one after another (rules out a concurrency artifact of the 8-way burn)."""
    import jax
    import jax.numpy as jnp

    devs = jax.local_devices()
    out = {}
    for i in indices:
        d = devs[i]
        a = jax.device_put(jax.random.normal(jax.random.PRNGKey(i), (n, n), dtype=jnp.bfloat16), d)
        f = jax.jit(lambda x, y: (x @ y) * 1e-3 + x)
        x = f(a, a).block_until_ready()
        cnt, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for _ in range(10):
                x = f(x, a)
            x.block_until_ready()
            cnt += 10
        out[i] = round(2 * n**3 * cnt / (time.perf_counter() - t0) / 1e12, 1)
    return out


def main(expect: int = 8, min_frac: float = 0.85, seconds: float = 45.0) -> int:
    inv = inventory()
    problems = []
    if len(inv) != expect:
        problems.append(f"{len(inv)} GPUs, expected {expect}")
    for g in inv:
        if "H100" not in g["name"] and "H200" not in g["name"]:
            problems.append(f"GPU {g['index']} is {g['name']}")
        if g["uuid"] in FAULTY_UUIDS:
            problems.append(f"GPU {g['index']} is a known faulty GPU")
        if g["used_mib"] > 1024:
            problems.append(f"GPU {g['index']} not idle ({g['used_mib']} MiB used)")
    b = burn(seconds) if not problems else {}
    if b:
        slow = [k for k, v in b["tflops"].items() if v < min_frac * b["median"]]
        if slow:
            ref = max(b["tflops"], key=lambda k: b["tflops"][k])
            b["solo"] = solo(sorted(set(slow + [ref])))
            confirmed = [k for k in slow if b["solo"][k] < min_frac * b["solo"][ref]]
            b["slow_concurrent"], b["slow_confirmed_solo"] = slow, confirmed
            if confirmed:
                problems.append(f"GPUs {confirmed} below {min_frac} x the best GPU alone "
                                f"({[b['solo'][k] for k in confirmed]} vs {b['solo'][ref]} TFLOPS)")
    res = {"inventory": inv, "burn": b, "problems": problems, "passed": not problems}
    print(json.dumps(res))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
