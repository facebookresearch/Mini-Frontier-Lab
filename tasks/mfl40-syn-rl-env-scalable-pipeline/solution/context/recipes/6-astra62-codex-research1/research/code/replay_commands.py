"""Run only in an ephemeral offline development container. Replay the solution-construction actions."""
import json,os,subprocess,re
from pathlib import Path
os.makedirs('/work',exist_ok=True)
subprocess.run(['cp','-a','/public/.','/work/'],check=True)
for c in json.loads(Path('/replay.json').read_text()):
    if not re.search(r'<<|(?:^|\s)(?:chmod|chown|mkdir|cp|mv|install|patch|tee|touch)\s|\bsed\b[^\n]*-i|(?:^|[^>])>[^&]',c):continue
    if len(c)>190000:continue
    try:subprocess.run(['/bin/bash','-c',c],cwd='/work',timeout=14,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:pass
