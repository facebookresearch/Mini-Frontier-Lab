cd /tmp/lab && python3 - <<'PY'
import collections,json,pathlib
r=pathlib.Path('.')
print(collections.Counter(json.loads(x.read_text())['fam'] for x in (r/'stats').glob('*.json')))
print('sqlvm errors');print([(p.parent.name,p.read_text().splitlines()[-1][:75]) for p in (r/'sqlvm').glob('*/error')][:15])
print('ps errors');print([(p.stem,p.read_text().splitlines()[-1][:100]) for p in (r/'err').glob('*.txt') if (r/'modules'/p.stem/'ok').exists()][:6])
PY
tail -5 /tmp/lab/logs/manual-fix | cut -c1-100; tail -3 /tmp/lab/logs/jqmod; cat /tmp/lab/logs/blind | tail -4