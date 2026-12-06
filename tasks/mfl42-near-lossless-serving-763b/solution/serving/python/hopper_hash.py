"""Load a small optional CPU accelerator and verify the installed pickle format."""
import fcntl
import hashlib
import importlib.util
import logging
import os
import pickle
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def fast_chain():
    if pickle.HIGHEST_PROTOCOL!=5:return None
    try:
        src=Path(__file__).with_name('hash_chain.c')
        suffix=sysconfig.get_config_var('EXT_SUFFIX')
        root=Path(os.environ['DSV41_OVERLAY_DIR'])/('cpu-'+hashlib.sha256(src.read_bytes()).hexdigest()[:16])
        root.mkdir(parents=True,exist_ok=True)
        so=root/('_hopper_hash'+suffix)
        with (root/'build.lock').open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            if not so.is_file():
                temp=so.with_name(so.name+'.tmp')
                subprocess.run(['cc','-O3','-fPIC','-shared','-I'+sysconfig.get_paths()['include'],
                        str(src),'-o',str(temp),'-l:libcrypto.so.3'],check=True,timeout=30,capture_output=True)
                os.replace(temp,so)
        spec=importlib.util.spec_from_file_location('_hopper_hash',so)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # End-to-end on this interpreter/crypto library before any use.
        data=[0,255,256,65535,65536,129000,-7,987,55244]*9
        hist=bytes(range(32))
        for look in (0,1,3,5):
            expected=[]
            for k in range(0,60,6):
                more=(None,*data[k+6:k+6+look]) if look else None
                item=(expected[-1] if expected else hist,tuple(data[k:k+6]),more)
                expected.append(hashlib.sha256(pickle.dumps(item,5)).digest())
            if mod.chain(data,hist,0,60,6,look)!=expected:return None
        return mod.chain
    except (OSError,ValueError,ImportError,subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('Using installed prefix hasher: %s',exc)
        return None
