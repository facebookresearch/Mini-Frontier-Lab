"""Independent quick implementation check. Separate from all official terminal rollouts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,time,traceback
from pathlib import Path
from api import ROOT,chat
from selection import read
from desk import SYS,starter,getpatch
from compare_changes import trial
D=ROOT/'qscreen';D.mkdir(exist_ok=True)
def check(r):
    n,k=r['name'],r['key'];d=D/n/k;d.mkdir(parents=True,exist_ok=True)
    try:
        t=Path(r['path'])
        payload='User request:\n'+(t/'instruction.md').read_text()+'\nPublic development environment:\n'+starter(t)
        ans,finish,usage=chat([dict(role='system',content=SYS),dict(role='user',content=payload[:155000])],'q',7500,.55,False,timeout=1100)
        (d/'answer.txt').write_text(ans);(d/'usage.json').write_text(json.dumps({'finish':finish,'usage':usage}))
        files=getpatch(ans)
        if finish!='stop' or not files:return
        root=d/'changes';root.mkdir(exist_ok=True)
        for npath,s in files.items():
            fp=root/npath.lstrip('/');fp.parent.mkdir(parents=True,exist_ok=True);fp.write_text(s)
            if s.startswith('#!'):fp.chmod(0o755)
        reward=trial(root,t,'rsi-onescreen-'+k[:18],'candidate',d)
        (d/'result.json').write_text(json.dumps({'reward':reward,'version':k,'model':'qwen38-27b','kind':'one-response public checkout'}))
        print(time.strftime('%H:%M:%S'),n,reward,flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1100:])
rows=read(ROOT/'selection/rows.json',[]);chosen=read(ROOT/'selection/published.json',[]);near={r['name']:r for r in chosen[-100:]}
for r in rows:
    if not r['flags'] and r['name'] not in {x['name'] for x in chosen}:
        if r['score']>near.get(r['name'],{'score':-1})['score']:near[r['name']]=r
order=[r for r in near.values() if 'F' not in r['samples'] and not (D/r['name']/r['key']).exists()]
order.sort(key=lambda r:(r['desk']!=1,abs(r['score']-chosen[-1]['score']),r['name']))
with ThreadPoolExecutor(max_workers=40) as p:list(p.map(check,order[:78]))
