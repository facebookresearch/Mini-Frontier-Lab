import os,json,time,signal,resource,itertools,math,multiprocessing
import model,fastimpl,workloads
def dump(x):return json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(',',':'))
def clone(x):return json.loads(dump(x))
def slowcheck(job):
    proc=multiprocessing.get_context('fork');recv,send=proc.Pipe(False)
    def worker():
        # Keep memory-bomb baselines off the host. A failure at this conservative memory cap is NOT counted as proof of exceeding the task budget.
        resource.setrlimit(resource.RLIMIT_AS,(600*1024**2,600*1024**2))
        def cb(*_):raise TimeoutError()
        signal.signal(signal.SIGPROF,cb);signal.setitimer(signal.ITIMER_PROF,18.2)
        try:
            x=model.evaluate(job);signal.setitimer(signal.ITIMER_PROF,0);send.send(('completed',dump(x)[:25000]))
        except TimeoutError:send.send(('exceed-18-cpu',None))
        except (MemoryError,OverflowError) as e:send.send(('allocation-inconclusive',repr(e)))
        except Exception as e:send.send(('baseline-error',repr(e)[:250]))
    p=proc.Process(target=worker);p.start();send.close()
    if recv.poll(75):
        try:r=recv.recv()
        except EOFError:r=('process-fault',None)
    else:r=('wall-cutoff',None)
    if p.is_alive():p.kill()
    p.join();return r
tested=0;ex=None;outputs=set();different=set();cert_small=0;cert_large=0;stalls=[];maxfast=0;conn=[]
def case(job,given=None,cflag=False,large=False):
    global maxfast,tested,ex
    assert type(job)==dict and len(dump(job))<650000 and model.valid_job(clone(job)),'input rejected by public valid_job'
    st=time.process_time();answer=fastimpl.fast(clone(job));maxfast=max(maxfast,time.process_time()-st)
    if maxfast>3.1:raise ValueError('reference >3.1 CPU seconds')
    actual=dump(answer)
    if not large:
        def cb(*_):raise TimeoutError('small direct evaluator exceeds 1.8 CPU seconds')
        signal.signal(signal.SIGPROF,cb);signal.setitimer(signal.ITIMER_PROF,1.8)
        try:naive=dump(model.evaluate(clone(job)))
        finally:signal.setitimer(signal.ITIMER_PROF,0)
        if actual!=naive:raise ValueError('small oracle disagreement on '+dump(job)[:300]+' expected '+naive[:120]+' got '+actual[:120])
        tested+=1;outputs.add(actual);different.add(dump(job))
        if ex is None:ex=[job,answer]
    if cflag and actual!=dump(given):raise ValueError('certificate mismatch for '+dump(job)[:201]+' expected '+dump(given)[:150]+' got '+actual[:150])
    return actual
for seed in (714392,19523,4171901):
    xs=list(itertools.islice(workloads.small_jobs(seed),45))
    if len(xs)<6:raise ValueError('too few small fixtures')
    for j in xs:case(clone(j))
    for j,y in itertools.islice(workloads.certified(seed,False),6):case(clone(j),y,True);cert_small+=1
    for j,y in itertools.islice(workloads.certified(seed,True),5):
        v=case(clone(j),y,True,True);cert_large+=1
        if seed==714392 and not any(c[0]=='exceed-18-cpu' for c in stalls) and len(stalls)<3:
            a,ret=slowcheck(j);stalls.append((a,len(dump(j))))
            if a=='completed' and len(v)<25000 and ret!=v:raise ValueError('large direct oracle disagrees')
if len(outputs)<4 or len(different)<8 or cert_small<4 or cert_large<4:raise ValueError('insufficient varied or certified workloads')
if not any(k=='exceed-18-cpu' for k,_ in stalls):raise ValueError('did not reproduce 18 CPU second naive workload: '+str(stalls))
print(json.dumps(dict(example=ex,small_agreement=tested,cert_small=cert_small,cert_large=cert_large,baseline=stalls,max_fast=maxfast)))
