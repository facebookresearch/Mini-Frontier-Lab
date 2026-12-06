"""Same relay as harness_ext.stream_relay, plus engine affinity: each conversation is pinned to one
data-parallel engine (X-data-parallel-rank) so that its prefix stays cached. Model outputs are unaffected."""
import sys, json, hashlib, httpx
sys.path.insert(0,'/app/harness')
from harness_ext import stream_relay as sr
_orig=httpx.Client.stream
def _stream(self, method, url, **kw):
    try:
        body=kw.get("json") or {}
        msgs=body.get("messages") or []
        key=json.dumps([m.get("content") for m in msgs[:2]])[:30000]
        rank=int(hashlib.sha256(key.encode()).hexdigest(),16)%2
        h=dict(kw.get("headers") or {}); h["X-data-parallel-rank"]=str(rank); kw["headers"]=h
    except Exception:
        pass
    return _orig(self, method, url, **kw)
httpx.Client.stream=_stream
sr.main()
