"""Place the pinned checkpoint arena and its CPU producers near this GPU
when Linux exposes a PCI CPU affinity. Respect the caller's affinity mask;
restore it on leaving the trainer call."""
from contextlib import contextmanager
from pathlib import Path
import os

def cpus(device):
    try:
        from cuda.bindings import driver
        err,cu=driver.cuDeviceGet(device.index)
        if int(err):return None
        err,pci=driver.cuDeviceGetPCIBusId(32,cu)
        if int(err):return None
        bus=pci.split(b'\x00')[0].decode().strip().lower()
        desc=(Path('/sys/bus/pci/devices')/bus/'local_cpulist').read_text().strip()
        cores=set()
        for term in desc.split(','):
            a,*b=map(int,term.split('-'))
            cores.update(range(a,(b[0] if b else a)+1))
        return cores
    except (ImportError,AttributeError,ValueError,OSError,RuntimeError):
        return None

@contextmanager
def near(cores):
    before=None
    if cores:
        try:
            allowed=os.sched_getaffinity(0);chosen=allowed & cores
            if chosen and chosen!=allowed:
                os.sched_setaffinity(0,chosen);before=allowed
        except (OSError,AttributeError):pass
    try:yield
    finally:
        if before is not None:os.sched_setaffinity(0,before)
