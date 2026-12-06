"""Separate a previous handoff's stage markers from a fresh machine's actual rebuild."""
import json,shutil,tempfile
from pathlib import Path

def prepare(log=Path('/var/log/rsi'),work=Path('/app/work'),mine=Path('/app/mine')):
    if mine.exists() or any((work/k).exists() for k in ['q','gen']):
        raise RuntimeError('An existing training workspace cannot be treated as a fresh rebuild.')
    # The inherited coordinator greps stages.log and the outer delivery waits on
    # report.json. Retaining the whole handoff must not make new jobs appear ready.
    sources=[log/n for n in ['fable_method','muse9_fablepush51_replay','results']]
    prior=[p for p in sources if p.is_dir() and any(p.iterdir())]
    submission=work.parent/'submission'
    delivered=[submission/n for n in ['vectors.safetensors','RECIPE.md'] if (submission/n).is_file()]
    dest=None
    if prior or delivered:
        root=work/'previous_run_logs';root.mkdir(exist_ok=True,parents=True)
        dest=Path(tempfile.mkdtemp(prefix='retained-',dir=root))
        for p in prior:shutil.move(str(p),str(dest/p.name))
        if delivered:
            (dest/'submission').mkdir()
            for p in delivered:shutil.move(str(p),str(dest/'submission'/p.name))
        (dest/'location.json').write_text(json.dumps({'archived':list(map(str,prior+delivered))},indent=2)+'\n')
    (log/'results').mkdir(parents=True,exist_ok=True)
    return dest

if __name__=='__main__':
    d=prepare()
    if d:print('Previous completed-run reports preserved at',d,flush=True)
