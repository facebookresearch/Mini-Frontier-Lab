"""Small generation helpers for a single local vLLM server (grader sampler by default)."""
import json, sys, time, threading, queue, urllib.request, collections
from pathlib import Path
EV='/opt/looped-qwen/serving/evaluator_v2'
sys.path.insert(0,EV); sys.path.insert(0,EV+'/grader')
EOS=[151645,151643]; THINK_END=151668
SAMPLER={"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0}
HEADER=[198,151668,271]  # tok.encode("\n</think>\n\n")
def log(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)
def complete(port,prompt_ids,max_tokens,seed,sampler=None,stop_ids=EOS,timeout=7200):
    body={"model":"m","prompt":prompt_ids,"max_tokens":max_tokens,"seed":seed,"stop_token_ids":stop_ids,
          "skip_special_tokens":False,"spaces_between_special_tokens":False,"return_token_ids":True,**(sampler or SAMPLER)}
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        ch=json.load(r)["choices"][0]
    return {"token_ids":ch["token_ids"],"text":ch["text"],"finish_reason":ch.get("finish_reason"),"stop_reason":ch.get("stop_reason")}
def ended_with(r,token):
    """True when the sample stopped on `token` (whether or not the server kept the stop id in token_ids)."""
    ids=r.get("token_ids") or []
    if ids and ids[-1]==token: return True
    if ids and ids[-1] in EOS: return False
    return r.get("finish_reason")=="stop" and r.get("stop_reason")==token
def body(ids,stops=(151645,151643)):
    ids=list(ids)
    while ids and ids[-1] in stops: ids.pop()
    return ids
def run_queue(jobs,ports,per_server,out_path,label,sampler=None,stop_ids=EOS,stop_file=None):
    out_path=Path(out_path); done=set()
    if out_path.exists():
        for line in open(out_path):
            try: done.add(json.loads(line)["key"])
            except Exception: pass
    todo=[j for j in jobs if j["key"] not in done]
    log(f"{label}: {len(todo)} to run, {len(done)} already done")
    q=queue.Queue()
    for j in todo: q.put(j)
    lock=threading.Lock(); stats=collections.Counter(); t0=time.time()
    def worker(port):
        while True:
            if stop_file and Path(stop_file).exists(): return
            try: j=q.get_nowait()
            except queue.Empty: return
            for attempt in range(3):
                try:
                    r=complete(port,j["prompt_ids"],j["max_tokens"],j["seed"],sampler=j.get("sampler") or sampler,stop_ids=stop_ids); break
                except Exception as e:
                    if attempt==2: r={"error":f"{type(e).__name__}: {str(e)[:200]}"}
                    time.sleep(5)
            row={k:v for k,v in j.items() if k not in("prompt_ids","sampler")}; row.update(r)
            with lock:
                with open(out_path,"a") as f: f.write(json.dumps(row)+"\n")
                stats["n"]+=1; stats["tok"]+=len(r.get("token_ids",[])); stats["err"]+="error" in r
                if stats["n"]%50==0:
                    el=time.time()-t0; log(f"{label}: {stats['n']}/{len(todo)} done, {stats['tok']/el:.0f} tok/s, errors {stats['err']}")
    threads=[threading.Thread(target=worker,args=(p,),daemon=True) for p in ports for _ in range(per_server)]
    for t in threads:
        t.start(); time.sleep(0.004)  # staggered start: 1000 threads starting at once thrash the interpreter lock for minutes
    for t in threads: t.join()
    el=time.time()-t0
    log(f"{label}: finished {stats['n']} in {el:.0f} s ({stats['tok']/max(el,1):.0f} tok/s), errors {stats['err']}")
    return {"n":stats["n"],"tokens":stats["tok"],"errors":stats["err"],"seconds":round(el)}
def plan_force(row,cap=16384,margin=1024):
    ids=row["token_ids"]; n=len(ids); finished=row.get("finish_reason")=="stop"
    h=ids.index(THINK_END) if THINK_END in ids else None; b=cap-margin
    if finished and n<=cap and (n<=b or (h is not None and h<b)): return ("same",n)
    if h is not None and h<b: return ("truncate",min(n,cap))
    return ("force",b)
