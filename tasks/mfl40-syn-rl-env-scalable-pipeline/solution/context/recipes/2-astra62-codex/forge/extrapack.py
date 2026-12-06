import importlib.util,concurrent.futures as F,time,traceback
from api import ROOT
spec=importlib.util.spec_from_file_location("cli_extra_builder",ROOT/"package.py")
pkg=importlib.util.module_from_spec(spec);spec.loader.exec_module(pkg)
def build(slug,kind,**kwargs):
    family=kind.split('_')[0]
    if "data" not in kwargs:kwargs["data"]=(ROOT/('raw'+family)/(slug+'.txt')).read_text()
    return pkg.build(slug,extra=family,**kwargs)
def go(pair):
    slug,kind=pair
    try:
        build(slug,kind);(ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'OK',slug,flush=True)
    except Exception as exc:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-4800:])
        print(time.strftime('%H:%M:%S'),'ERR',slug,str(exc)[-180:].replace('\n',' '),flush=True)
if __name__=='__main__':
    seen={}
    with F.ThreadPoolExecutor(max_workers=10) as pool:
        while True:
            jobs=[]
            for kind in ('source','perf'):
                for path in sorted((ROOT/('raw'+kind)).glob('*.txt')):
                    if (ROOT/'candidates'/path.stem).is_dir() or seen.get(path)==path.stat().st_mtime_ns:continue
                    seen[path]=path.stat().st_mtime_ns;jobs.append(pool.submit(go,(path.stem,kind+'_prompt')))
            for f in F.as_completed(jobs):f.result()
            time.sleep(2)
