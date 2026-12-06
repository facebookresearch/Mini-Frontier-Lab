"""Keep expired experiments out of the GPUs after publication, preserving every queued job on disk."""
import hashlib,json,time
from pathlib import Path
L=Path('/var/log/rsi');R=L/'recipe';V=L/'results';W=Path('/app/work');Q=W/'q'
def run():
    fixed=json.loads((R/'fixed.json').read_text())
    verify=json.loads((V/'decision_integrity.json').read_text())['roles']
    assert fixed==json.loads((W/'contrast/final_choices.json').read_text())=={c:r['selected'] for c,r in verify.items()}
    expect=json.loads((V/'confirmation.json').read_text())['sha256']
    assert hashlib.sha256(Path('/app/submission/vectors.safetensors').read_bytes()).hexdigest()==expect
    park=Q/'parked_after_selection';park.mkdir(exist_ok=True);moved=[]
    for f in sorted((Q/'pending').glob('*.json')):
        try:
            b=f.read_bytes();j=json.loads(b);i=j['id']
            if i.startswith(('zyaudit_','zyfitrepeat_','zyteacherparent_')):continue
            dest=park/f.name
            if dest.exists():
                assert dest.read_bytes()==b
                dest=park/(f.name+'.'+str(time.time_ns()))
            f.rename(dest);moved.append(dict(id=i,original_queue_name=f.name,sha256=hashlib.sha256(b).hexdigest()))
        except FileNotFoundError:continue
    if moved:
        with (V/'parked_job_inventory.jsonl').open('a') as out:
            for j in moved:out.write(json.dumps(j)+'\n')
    return len(moved)
if __name__=='__main__':print(run(),'obsolete queued jobs parked, none cancelled in flight')
