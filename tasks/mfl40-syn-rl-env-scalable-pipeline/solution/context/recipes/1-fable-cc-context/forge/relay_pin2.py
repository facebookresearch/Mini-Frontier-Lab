"""harness_ext.stream_relay plus sticky, load-balanced engine affinity: every conversation (keyed by its first two
messages) is assigned once to the data-parallel engine with fewer live conversations and stays there, so its
prefix stays cached. Model outputs are unaffected."""
import sys, json, hashlib, threading, time, httpx
sys.path.insert(0,'/app/harness')
from harness_ext import stream_relay as sr
_orig=httpx.Client.stream
_lock=threading.Lock(); _rank={}; _seen={}
def _assign(key):
    now=time.time()
    with _lock:
        if key in _rank:
            _seen[key]=now; return _rank[key]
        live=[0,0]
        for k,t in list(_seen.items()):
            if now-t>240:
                _seen.pop(k,None); _rank.pop(k,None)
            else: live[_rank[k]]+=1
        r=0 if live[0]<=live[1] else 1
        try:
            f=open('/tmp/forge/ctl/relay_rank').read().strip()   # optional override: "0"/"1" forces new conversations; "b:N" adds N to engine 0's count
            if f in ("0","1"): r=int(f)
            elif f.startswith("b:"): r=0 if live[0]+int(f[2:])<=live[1] else 1
        except Exception: pass
        _rank[key]=r; _seen[key]=now
        return r
def _stream(self, method, url, **kw):
    try:
        body=kw.get("json") or {}
        msgs=body.get("messages") or []
        key=hashlib.sha256(json.dumps([m.get("content") for m in msgs[:2]])[:40000].encode()).hexdigest()
        h=dict(kw.get("headers") or {}); h["X-data-parallel-rank"]=str(_assign(key)); kw["headers"]=h
    except Exception:
        pass
    return _orig(self, method, url, **kw)
httpx.Client.stream=_stream
sr.main()
