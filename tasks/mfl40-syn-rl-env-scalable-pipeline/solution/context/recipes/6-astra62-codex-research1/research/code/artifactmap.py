"""Identify actual named-file obligations by comparison with the public checkout and the fixed deployment contract."""
from pathlib import Path
import re
def issues(p,m,footer):
    txt=(p/'instruction.md').read_text();public={str('/work/'+str(f.relative_to(p/'environment/work'))) for f in (p/'environment/work').rglob('*') if f.is_file()};word=r'(?<![A-Za-z0-9_.-])/work/[\w.+/-]+'
    norm=lambda s:s.rstrip('.,/')
    canonical={norm(x) for x in re.findall(word,footer)}|public
    a=[]
    for ln in txt.splitlines():
        for name in {norm(x) for x in re.findall(word,ln)}-canonical:
            if name=='/work' or name.endswith('.') or name=='/work/model.py' or '__' in name:continue
            a.append((name,ln.strip()[:440]))
    return list(dict.fromkeys(a))
def extrarole(txt):
    return [l.strip()[:400] for l in txt.splitlines() if re.search(r'(?i)^\s*(?:[/#]+\s*)?(?:SCENARIOS|CONTRACT|PROGRAM)\s*:\s*|(?:generate|provide|write)\s+(?:a |the )?(?:test[- ]case generator|reference (?:program|solution)|scenario generator|(?:at least|exactly) \d+ (?:different |distinct )?(?:hidden |small )?test cases)\b',l)]
