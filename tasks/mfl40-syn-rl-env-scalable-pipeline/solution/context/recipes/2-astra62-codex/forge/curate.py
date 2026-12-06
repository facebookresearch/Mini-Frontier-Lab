"""Keep a verified, bounded snapshot of the best available original tasks."""
import collections
import fcntl
import json
import shutil
import subprocess
import time
import traceback
from api import ROOT
from selection import evaluate, select, snapshot

def replace_json(p, obj):
    q=p.with_suffix(".next")
    q.write_text(json.dumps(obj))
    q.replace(p)

def run():
    folder=ROOT/'selection'
    lock=(folder/'publisher.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (ROOT/'managed-output').touch()
    while True:
        try:
            rows=evaluate()
            chosen=select(rows)
            replace_json(folder/'rows.json',rows)
            replace_json(folder/'chosen.json',chosen)
            old=json.loads((folder/'published.json').read_text()) if (folder/'published.json').is_file() else []
            if {x['key'] for x in old}!={x['key'] for x in chosen} and chosen:
                snapshot(chosen)
                result=subprocess.run(['python3','/opt/rsi/check_submission.py'],capture_output=True,text=True,check=True)
                summary=json.loads(result.stdout.splitlines()[-1])
                if summary['format_ok']!=len(chosen) or summary['ignored_beyond_cap'] or summary['folders']!=len(chosen):
                    raise RuntimeError(summary)
                print(time.strftime('%H:%M:%S'),summary,dict(collections.Counter(x['kind'] for x in chosen)),flush=True)
                for stale in sorted(folder.glob('tasks-*'))[:-2]:
                    if stale.is_dir() and stale.name[6:].isdigit():
                        shutil.rmtree(stale)
            elif chosen:
                replace_json(folder/'published.json',chosen)
        except Exception:
            print(traceback.format_exc()[-1200:],flush=True)
        if (ROOT/'curation-stop').exists():
            break
        time.sleep(55)
if __name__=='__main__':run()
