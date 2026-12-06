"""Writes ctl/relay_rank so that the sticky relay assigns new conversations to the less loaded Qwen engine."""
import time, urllib.request
while True:
    try:
        t=urllib.request.urlopen("http://127.0.0.1:8001/metrics",timeout=10).read().decode()
        kv={}; ld={0:0.0,1:0.0}
        for line in t.splitlines():
            for e in (0,1):
                tag=f'engine="{e}"'
                if tag not in line or line.startswith("#"): continue
                v=float(line.rsplit(" ",1)[1])
                if line.startswith("vllm:kv_cache_usage_perc{"): kv[e]=v
                elif line.startswith("vllm:num_requests_running{") or line.startswith("vllm:num_requests_waiting{"): ld[e]+=v
        # primary: KV usage; tie-break by load
        s0=kv.get(0,0)+ld[0]/400.0; s1=kv.get(1,0)+ld[1]/400.0
        open('/tmp/forge/ctl/relay_rank','w').write("0" if s0<=s1 else "1")
    except Exception as e:
        pass
    time.sleep(4)
