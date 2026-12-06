cd /tmp/lab && python3 - <<'PY'
import pathlib,collections,json,pack
r=pathlib.Path('.');counts=collections.defaultdict(collections.Counter)
for p in (r/'raw').glob('*.txt'):
 try:f=json.loads((r/'work'/(p.stem+'.info')).read_text())['fam'];parts=pack.sections(p.read_text());e=(r/'err'/(p.stem+'.txt')).read_text() if (r/'err'/(p.stem+'.txt')).exists() else ''
 except:continue
 state='ok' if (r/'cand'/p.stem).exists() else 'no headers' if not parts else 'incomplete' if not {'OVERVIEW','CONTRACT','PROFILE'}<=set(parts) else 'cap/test' if 'case ' in e or 'seed=' in e else 'syntax/other'
 counts[f][state]+=1
print({k:dict(v) for k,v in counts.items()})
PY
date -u; rg 'Unsupported workstation syntax|SyntaxError:' /tmp/lab/err/scanline-edge-span-clip.txt | head -3; ls /tmp/lab/rank | wc -l; cat /tmp/lab/prompts/base | head -1 | cut -c1-70