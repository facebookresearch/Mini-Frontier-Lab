import sys,time
sys.path.insert(0,"/tmp/forge")
from api import chat
import concurrent.futures as F
def run(tag, **kw):
    t=time.time()
    try:
        c,r,u,th=chat([dict(role="user",content="Write a Python function that merges overlapping intervals given as a list of [start,end] pairs, then explain edge cases. Keep the answer under 200 words.")],**kw)
        return tag, round(time.time()-t,1), r, u.get("completion_tokens"), len(c), len(th), (u.get("completion_tokens_details") or {})
    except Exception as e:
        return tag, "ERR", str(e)[:300]
jobs=[("d-think-b600",dict(engine="d",thinking=True,budget=600,max_tokens=4000)),
      ("d-think-nobudget",dict(engine="d",thinking=True,budget=0,max_tokens=4000)),
      ("d-nothink",dict(engine="d",thinking=False,max_tokens=4000)),
      ("d-think-high",dict(engine="d",thinking=True,budget=0,max_tokens=6000,effort="high")),
      ("q-think",dict(engine="q",thinking=True,max_tokens=4000)),
      ("q-nothink",dict(engine="q",thinking=False,max_tokens=4000))]
with F.ThreadPoolExecutor(8) as ex:
    for r in ex.map(lambda j: run(j[0],**j[1]), jobs): print(r)
