from packx import *
def run(p):
    raw=p.read_text();s=p.stem
    try:
        cap=buildx(s,raw)
        wr(R/'meta'/(s+'.json'),json.dumps(cap));(R/'progress'/(s+'.err')).unlink(missing_ok=True)
        print('PACK',s,cap,flush=True)
    except Exception as e:
        wr(R/'progress'/(s+'.err'),traceback.format_exc()[-6000:])
        print('FAIL',s,str(e)[-230:].replace('\n',' '),flush=True)
if __name__=='__main__':
    seen=set()
    with F.ThreadPoolExecutor(int(sys.argv[1])) as x:
        while True:
            for p in (R/'raw').glob('*.txt'):
                if p in seen or (R/'candidates'/p.stem).exists() or (R/'progress'/(p.stem+'.err')).exists():continue
                seen.add(p);x.submit(run,p)
            time.sleep(1.2)
