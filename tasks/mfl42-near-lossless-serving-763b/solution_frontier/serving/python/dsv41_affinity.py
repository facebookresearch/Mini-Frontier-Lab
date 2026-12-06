"""CPU affinity of a GPU worker: the CPUs of the NUMA node closest to its GPU, intersected with the allowed set."""
import os


def _cpulist(s):
    out = set()
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def pin(local_rank: int) -> None:
    if os.environ.get("DSV41_NUMA_PIN", "1") != "1":
        return
    import pynvml
    pynvml.nvmlInit()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    phys = int(vis.split(",")[local_rank]) if vis else local_rank
    h = pynvml.nvmlDeviceGetHandleByIndex(phys)
    bus = pynvml.nvmlDeviceGetPciInfo(h).busId
    bus = bus.decode() if isinstance(bus, bytes) else bus
    bus = bus.lower()
    # nvml gives 00000000:04:00.0; sysfs uses 0000:04:00.0
    dom, rest = bus.split(":", 1)
    sys_bus = dom[-4:] + ":" + rest
    with open(f"/sys/bus/pci/devices/{sys_bus}/numa_node") as f:
        node = int(f.read().strip())
    if node < 0:
        return
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        cpus = _cpulist(f.read())
    allowed = cpus & os.sched_getaffinity(0)
    if not allowed:
        return
    # every thread of this process
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), allowed)
        except OSError:
            pass
