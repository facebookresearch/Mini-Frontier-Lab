cd /work/forge && python3 - <<'EOF'
import json, difflib, sys
sys.path.insert(0,'/work/forge')
from common import R
import trim
for n in ['undo-redo-section-stack','ps-priority-stack-overlap']:
    j=json.loads((R/'spec'/(n+'.json')).read_text()); tk=(R/'ticket'/(n+'.md')).read_text()
    r=trim.trimmed(tk,[f['quote'] for f in j['false']])
    for l in difflib.unified_diff(tk.split('\n'), r[0].split('\n'), lineterm='', n=0):
        if not l.startswith(('---','+++','@@')): print(l[:400])
    print('======')
EOF
python3 - <<'EOF'
p='/work/forge/finalize.py'; s=open(p).read()
a="    if j['false']: return False\n"
assert a in s
s=s.replace(a,"""    tk = tkp.read_text().strip(); cat = 'clean'
    if j['false']:
        if len(j['false']) > MAXDEL: return False
        r = __import__('trim').trimmed(tk, [f['quote'] for f in j['false']])
        if not r or len(r[0].split()) < 150 or not r[0].startswith('#'): return False
        tk = r[0]; cat = 'trimmed'
""")
b="    wr(dst / 'instruction.md', tkp.read_text().strip() + '\\n\\n' + io + '\\n'); return True"
assert b in s
s=s.replace(b,"    wr(dst / 'instruction.md', tk + '\\n\\n' + io + '\\n'); wr(R / 'fincat' / (s + '.txt'), cat); return True")
s=s.replace("def final_folder(s):","MAXDEL = 3\ndef final_folder(s):",1)
open(p,'w').write(s)
p='/work/forge/assemble.py'; s=open(p).read()
a='        if not j["false"] and (R / \'cand\' / j[\'name\']).exists() and eff_ok(j[\'name\']): out.append(j[\'name\'])'
assert a in s
s=s.replace(a,"        if len(j['false']) <= finalize.MAXDEL and (R / 'cand' / j['name']).exists() and eff_ok(j['name']): out.append(j['name'])")
s=s.replace("    todo = [n for n in names if not (R / 'final' / n / 'instruction.md').exists()]","    (R / 'fincat').mkdir(exist_ok=True)\n    todo = [n for n in names if not (R / 'final' / n / 'instruction.md').exists()]")
open(p,'w').write(s)
EOF
python3 -c "
import ast
for f in ('finalize','assemble'): ast.parse(open('/work/forge/%s.py'%f).read())
print('ok')"; date