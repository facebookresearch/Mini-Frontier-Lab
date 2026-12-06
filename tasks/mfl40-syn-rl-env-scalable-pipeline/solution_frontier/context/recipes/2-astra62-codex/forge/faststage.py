import os,shutil,time,json,traceback
from api import ROOT
from refine import kindof
from sharedhash import digest
def stage(t):
    name=t.name;out=ROOT/'reviewed'/name
    if out.exists() or not (t/'task.toml').is_file():return
    lock=ROOT/'refinelocks'/name
    try:lock.mkdir()
    except FileExistsError:return
    try:
        if out.exists():return
        kind,raw=kindof(name)
        tmp=ROOT/'reviewed'/('.'+name+'-early')
        if tmp.exists():shutil.rmtree(tmp)
        shutil.copytree(t,tmp);ver=ROOT/'revisions'/name;ver.mkdir(exist_ok=True)
        (ver/'final.txt').write_text(raw.read_text())
        (ver/'record.json').write_text(json.dumps(dict(kind=kind,stage='first successful capture, independent quality review after admission')))
        os.rename(tmp,out);print(time.strftime('%H:%M:%S'),name,flush=True)
    finally:lock.rmdir()
while True:
    for t in list((ROOT/'candidates').iterdir()):
        if t.name.startswith('.'):continue
        try:stage(t)
        except Exception:print(traceback.format_exc()[-450:],flush=True)
    time.sleep(3)
