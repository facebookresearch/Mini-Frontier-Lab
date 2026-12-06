import json,os,shutil
n=0;kept=0
for l in open('/app/work/ideas_w2.jsonl'):
    s=json.loads(l)['slug']; d='/app/work/cands/'+s
    if os.path.isdir(d):
        if os.path.exists(d+'/events.jsonl'): kept+=1; continue
        shutil.rmtree(d); n+=1
print('removed',n,'kept',kept)
p='/app/work/orch2.py'
s=open(p).read()
a='''async def gchat(prio, *a, kind=None, **kw):
    await GATE.acquire(prio)
    try:
        if kind and time.time() > cutoff(kind):
            return None, "cutoff", {}
        return await chat(*a, conc=100000, **kw)
    finally:
        GATE.release()'''
assert a in s
s = s.replace(a,'''GATE_QW = Gate(WORK / "cap_qw.txt", 48)
ROUTE = WORK / "route.json"
_route = {"t": 0, "v": {}}
def route():
    if time.time() - _route["t"] > 5:
        _route["t"] = time.time()
        try: _route["v"] = json.loads(ROUTE.read_text())
        except Exception: pass
    return _route["v"]

async def gchat(prio, *a, kind=None, use_qw=False, **kw):
    g = GATE_QW if use_qw else GATE
    await g.acquire(prio)
    try:
        if kind and time.time() > cutoff(kind):
            return None, "cutoff", {}
        if use_qw:
            kw.pop("effort", None)
            kw["tag"] = kw.get("tag", "") + "_qw"
            return await chat(*a, conc=100000, model=QW, extra={"chat_template_kwargs": {"reasoning_effort": route().get("qw_effort", "medium")}}, **kw)
        return await chat(*a, conc=100000, **kw)
    finally:
        g.release()''')
a='''class Gate:
    def __init__(self):
        self.q = []; self.inflight = 0; self._cap = 100; self._t = 0
    def cap(self):
        if time.time() - self._t > 5:
            self._t = time.time()
            try: self._cap = int(CAPFILE.read_text().strip())
            except Exception: pass
        return self._cap'''
assert a in s
s = s.replace(a,'''class Gate:
    def __init__(self, capfile=None, default=100):
        self.q = []; self.inflight = 0; self._cap = default; self._t = 0; self.capfile = capfile or CAPFILE
    def cap(self):
        if time.time() - self._t > 5:
            self._t = time.time()
            try: self._cap = int(self.capfile.read_text().strip())
            except Exception: pass
        return self._cap''')
a='''async def gen_files(prompt, tag, effort, base_files=None, prio=5):
    for attempt in range(2):
        content, fin, usage = await gchat(prio, [{"role": "user", "content": prompt}], kind=("write" if tag.startswith("write") else "repair"), max_tokens=budget(prompt), effort=effort, temperature=0.7, tag=tag)'''
assert a in s
s = s.replace(a,'''async def gen_files(prompt, tag, effort, base_files=None, prio=5):
    for attempt in range(2):
        use_qw = tag.startswith("repair") and random.random() < float(route().get("repair_qw_frac", 0))
        content, fin, usage = await gchat(prio, [{"role": "user", "content": prompt}], kind=("write" if tag.startswith("write") else "repair"), use_qw=use_qw, max_tokens=(30000 if use_qw else budget(prompt)), effort=effort, temperature=0.7, tag=tag)''')
a='''        content, fin, usage = await gchat(0, [{"role": "user", "content": prompts.REVIEW.format(files=pkg)}], max_tokens=budget(pkg, 30000), effort="high", temperature=0.3, tag="review2")'''
assert a in s
s = s.replace(a,'''        rq = route().get("review", "qw") == "qw"
        content, fin, usage = await gchat(0, [{"role": "user", "content": prompts.REVIEW.format(files=pkg)}], use_qw=rq, max_tokens=(24000 if rq else budget(pkg, 30000)), effort="high", temperature=0.3, tag="review2")''')
a='''    asyncio.get_event_loop().create_task(GATE.ticker())'''
assert a in s
s = s.replace(a,'''    asyncio.get_event_loop().create_task(GATE.ticker()); asyncio.get_event_loop().create_task(GATE_QW.ticker())''')
open(p,'w').write(s)
import ast; ast.parse(s); print('ok')
json.dump({"review":"qw","repair_qw_frac":0.0,"qw_effort":"medium"}, open('/app/work/route.json','w'))
