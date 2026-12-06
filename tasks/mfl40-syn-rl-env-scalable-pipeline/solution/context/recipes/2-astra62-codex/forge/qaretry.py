from quality import QA,digest,judge,ROOT,F,time
def main():
    seen=set();jobs={}
    with F.ThreadPoolExecutor(max_workers=22) as pool:
        while True:
            for f in QA.glob('*/*.error'):
                key=f.stem;t=ROOT/'admitted'/f.parent.name
                if key in seen or f.with_suffix('.json').exists() or not t.is_dir() or digest(t)!=key:continue
                if len(jobs)>=22:break
                seen.add(key);jobs[pool.submit(judge,t,key,True)]=f
            for job in list(jobs):
                if job.done():job.result();del jobs[job]
            time.sleep(5)
if __name__=='__main__':main()
