"""Drop agent records that are infrastructure failures (not attempts) and release their claims so they are retried."""
import json, os
from pathlib import Path
R=Path('/tmp/forge'); n=0
for f in (R/'ag').glob('*.json'):
    try: r=json.loads(f.read_text())
    except Exception: continue
    if r.get('category') in ('infrastructure_failure','missing'):
        f.unlink(); n+=1
        try: os.rmdir(R/'aglock'/f"{r['slug']}.{r['seed']}.{r['dg']}")
        except Exception: pass
for f in (R/'ag0').glob('*.json'):
    try: r=json.loads(f.read_text())
    except Exception: continue
    if r.get('category') in ('infrastructure_failure','missing'):
        f.unlink(); n+=1
        try: os.rmdir(R/'aglock'/f"v0.{r['slug']}")
        except Exception: pass
print("removed",n)
