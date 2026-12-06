"""Load the current code afresh at each evidence/publishing cycle; keep first valid delivery in place."""
from live import *
from pathlib import Path
L=Path('/var/log/rsi/research')
def sub(name):
    z=subprocess.run([sys.executable,str(R/(name+'.py'))],cwd=R,capture_output=True,timeout=155)
    if z.returncode:print('SNAPERROR',name,z.stderr.decode(errors='replace')[-750:],flush=True)
    else:print(name,z.stdout.decode(errors='replace')[-220:].strip(),flush=True)
if __name__=='__main__':
    last=0
    while not (R/'ctl'/'freeze-delivery').exists():
        start=time.time()
        for k in ('passport','selection','evidence','quality_report','research_report'):sub(k)
        if start-last>=165:
            m=read(R/'selection/manifest.json',{});e=read(R/'effort/current.json',{})
            with (L/'NOTES.md').open('a') as f:f.write('\n'+time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())+f" rolling publication: {len(m.get('rows',[]))} folders; {sum(r.get('final',False) for r in m.get('rows',[]))} exact audited admissions; {len(list((R/'adm').glob('*.json')))} original official receipts, {len(list((R/'outcomes').glob('*.json')))} actual agent ending receipts; work census: {e.get('pending','?')} censored.\n")
            last=start
        time.sleep(max(15,79-(time.time()-start)))
