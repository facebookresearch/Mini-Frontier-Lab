from api import ROOT
from sharedhash import digest
import json,time
while True:
    current={t.name:digest(t) for t in (ROOT/'admitted').iterdir() if (t/'task.toml').is_file() and not t.name.startswith('.')}
    for r in (ROOT/'registry').glob('*.json'):
        try:
            j=json.loads(r.read_text());n,k=j['task'],j['digest'];d=ROOT/'studies'/r.stem[:-(len(n)+1)]
            stop=d/'superseded'
            if not stop.is_dir() or (stop/n).exists() or current.get(n)==k:continue
            replacements=ROOT/'upgrades'/n/k
            if not (replacements/'finished').is_file():continue
            mode=(replacements/'reason.txt').read_text().splitlines()[0]
            if mode not in ('quality','mechanical','differential','blind','public','observed','contract'):continue
            if not current.get(n):continue
            # Only retire a version with a concrete material defect and an admitted successor.
            (stop/n).write_text(mode+' rework, published successor '+current[n]+'\n')
            print(time.strftime('%H:%M:%S'),d.name,n,mode,flush=True)
        except (FileNotFoundError,ValueError):pass
    time.sleep(30)
