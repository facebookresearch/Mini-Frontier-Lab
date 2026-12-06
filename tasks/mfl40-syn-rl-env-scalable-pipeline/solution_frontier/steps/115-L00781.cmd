cd /tmp/lab && python3 - <<'PY'
import pathlib,json,collections
r=pathlib.Path('.');z=collections.Counter()
for p in (r/'err').glob('*.txt'):
 try:f=json.loads((r/'work'/(p.stem+'.info')).read_text())['fam']
 except:continue
 if f!='rpc':continue
 t=p.read_text().splitlines();i=[v for v in t if v.startswith(('NameError:', 'ValueError:', 'KeyError:', 'RuntimeError:', 'TypeError:', 'AttributeError:', 'IndexError:','SyntaxError:')) and 'Traceback' not in v and 'seed=' not in v];z[(i or ['other'])[0].split(': ')[-1][:75]]+=1
print(z.most_common(12))
PY
ls /tmp/lab/cand | rg 'rational|sparse-packing' | head -8; wc -l /tmp/lab/logs/jqmod; tail -2 /tmp/lab/logs/confirm | cut -c1-110