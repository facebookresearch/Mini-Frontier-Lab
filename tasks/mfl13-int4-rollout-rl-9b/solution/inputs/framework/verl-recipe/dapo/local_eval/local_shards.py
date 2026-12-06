"""Run local independent inference workers. A port race can be retried before a worker has sampled."""
import os,signal,subprocess,sys,time
from pathlib import Path

def run_shards(a,devices,extra_env=None):
    out=Path(a.out);live={};attempts=[0]*len(devices)
    def launch(rank):
        d=devices[rank]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=d,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 TOKENIZERS_PARALLELISM='false',VLLM_LOGGING_LEVEL='WARNING',VLLM_WORKER_MULTIPROC_METHOD='spawn')
        if extra_env:env.update(extra_env)
        attempts[rank]+=1
        with (out/f'worker{rank}.log').open('w') as f:
            live[rank]=subprocess.Popen([sys.executable,*sys.argv,'--rank',str(rank)],env=env,stdout=f,
                                        stderr=subprocess.STDOUT,start_new_session=True)
    try:
        # Avoid having eight local rendezvous servers request ephemeral ports simultaneously.
        time.sleep(float(int(devices[0]))*.7)
        for rank in range(len(devices)):
            if rank:time.sleep(1.4)
            launch(rank)
        while live:
            for rank,proc in list(live.items()):
                code=proc.poll()
                if code is None:continue
                del live[rank]
                if code==0:continue
                log=out/f'worker{rank}.log'
                if attempts[rank]<3 and 'EADDRINUSE' in log.read_text(errors='replace') and not (out/f'samples{rank}.jsonl').exists():
                    log.rename(out/f'worker{rank}.port_race{attempts[rank]}.txt')
                    print(f'Retrying rank {rank} after a local port collision during startup.',flush=True)
                    launch(rank)
                else:raise RuntimeError(f'worker failure: {log} (exit {code})')
            if live:time.sleep(3)
    finally:
        for proc in live.values():
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for proc in live.values():
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
