python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pack.py')
s=p.read_text();a=s.index(' marks=list(');b=s.index('def write(',a)
s=s[:a]+''' marks=list(re.finditer(r'===[ \\t]*(OVERVIEW|SCHEMA|CONTRACT|PROGRAM|PROFILE|END)[ \\t]*===',s))
 result={}
 for i,m in enumerate(marks):
  k=m[1];txt=s[m.end():marks[i+1].start() if i+1<len(marks) else None].strip()
  if k not in ('OVERVIEW','END'):
   blocks=re.findall(r'\`\`\`(?:python3?|sqlite3?|sql|py|text)?[ \\t]*\\r?\\n(.*?)\\n[ \\t]*\`\`\`',txt,flags=re.S|re.I)
   if blocks:txt=max(blocks,key=len)
  result[k]=body(txt)
 return result
'''.replace('\\`','`')+s[b:]
p.write_text(s)
p=Path('/tmp/lab/verify.tpl');s=p.read_text().replace('db.executescript(SCHEMA)','db.executescript(SCHEMA)\n    db.execute("PRAGMA defer_foreign_keys=ON")');p.write_text(s)
PY
ps -eo pid,comm,args | rg '^ *[0-9]+ python3 +python3 -u pack.py' | head
pkill -TERM -f '^python3 -u pack.py' || true
cd /tmp/lab && python3 -u pack.py 16 >> logs/pack 2>&1