import json, glob, time, subprocess, os
from pathlib import Path
done = set()
n = 0
import re as _re
for _f in glob.glob('/app/gen/redo_*.jsonl'):
    n = max(n, int(_re.search(r'redo_(\d+)', _f).group(1)))
    for _l in open(_f):
        _d = json.loads(_l); done.add(_re.sub(r'[^a-z0-9-]+', '-', _d['slug'].lower()).strip('-')[:60])
while True:
    items = []
    for f in glob.glob('/app/gen/state/*.json'):
        if Path(f).name.count('.') > 1: continue
        try: s = json.load(open(f))
        except Exception: continue
        if s.get('status') == 'parse_fail' and s['slug'] not in done and s.get('finish') == 'length':
            done.add(s['slug']); items.append(s['idea'])
    if items:
        n += 1
        lst = f'/app/gen/redo_{n}.jsonl'
        with open(lst, 'w') as fo:
            for it in items: fo.write(json.dumps(it) + "\n")
        env = dict(os.environ, REDO_PARSEFAIL="1", THINK="0", PYTHONPATH="/app/harness", VAL_CONC="20", PROMPT_VERSION="hard")
        subprocess.Popen(["/opt/harness-venv/bin/python", "pipeline.py", lst, str(len(items))], cwd="/app/gen", env=env,
                         stdout=open(f'/app/gen/pipe_redo_{n}.log', 'w'), stderr=subprocess.STDOUT)
        print("launched", lst, len(items), flush=True)
    time.sleep(120)
