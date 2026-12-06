"""Choose the less full local Qwen replica for author-side short requests only; the actual agent harness remains unmodified."""
import urllib.request,time,re
last=[0,None]
def hdr(engine):
    h={'Content-Type':'application/json'}
    if engine!='q':return h
    try:
        if time.monotonic()-last[0]>8:
            txt=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=1).read().decode()
            rates={int(k):float(v) for k,v in re.findall(r'^vllm:kv_cache_usage_perc\{engine="(\d+)",[^}]*\} ([0-9.eE+-]+)',txt,re.M)}
            last[:]=[time.monotonic(),min(rates,key=rates.get) if len(rates)>1 and max(rates.values())-min(rates.values())>.12 else None]
        if last[1] is not None:h['X-data-parallel-rank']=str(last[1])
    except Exception:pass
    return h
