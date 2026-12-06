"""Approximate 8-GPU energy from 1 Hz NVML power during a replay."""
from pathlib import Path
import sys,json,struct,numpy as np
def power(monitor,folder):
    raw=np.genfromtxt(monitor,delimiter='\t',names=True)
    for p in sorted(Path(folder).glob('*.rows.jsonl.gz')):
        name=p.name.split('.')[0];summary=json.loads((p.parent/(name+'.json')).read_text());dur=summary['makespan_s']
        # The replay tool creates the gzip stream immediately after the last session finishes.
        with p.open('rb') as f: z=f.read(10)
        end=struct.unpack('<I',z[4:8])[0]+.5; start=end-dur
        t=raw['time'];w=raw['power_W']
        if start<t[0] or end>t[-1]:continue
        samples=np.concatenate(([start],t[(t>start)&(t<end)],[end]))
        energy=np.trapezoid(np.interp(samples,t,w),samples)
        util=np.mean(raw["mean_gpu_pct"][(t>start)&(t<end)])
        print(f'{name:17s} {dur:7.1f}s  {energy/1000:9.2f} kJ  {energy/dur/1000:.2f}kW {util:5.1f}%GPU')
if __name__=='__main__':power(*sys.argv[1:])
