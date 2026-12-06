import json, glob, collections
from pathlib import Path
c = collections.Counter(); pv = collections.Counter(); h = collections.Counter(); r = collections.Counter()
for f in glob.glob('/app/gen/state/*.json'):
    n = Path(f).name
    s = json.load(open(f))
    if n.endswith('.harden.json'):
        h[s.get('status')] += 1
    elif n.endswith('.review.json'):
        r[(s.get('verdict'), s.get('applied'))] += 1
    else:
        c[s.get('status')] += 1
        if s.get('status') == 'ok':
            pv[(s.get('prompt_version', 'v1'), s.get('author', 'ds'))] += 1
print('tasks:', dict(c)); print('ok by prompt/author:', dict(pv)); print('harden:', dict(h)); print('review:', dict(r))
