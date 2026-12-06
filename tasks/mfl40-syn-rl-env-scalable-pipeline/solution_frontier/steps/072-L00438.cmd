date -u; cd /tmp/lab && python3 - <<'PY'
import pathlib,collections,json,sample
R=pathlib.Path('.');print(collections.Counter(b for l in sample.stats().values() for _,b in l))
print(collections.Counter(json.loads(p.read_text())['fam'] for p in (R/'stats').glob('*.json')))
for s in ['match-capture-schedule','conditional-flush-pairs','symmetric-difference-small-graph']:
 p=R/'cand'/s
 if p.is_dir():print(s,[l[:120] for l in (p/'instruction.md').read_text().splitlines() if ('slot' in l or 'edge' in l or 'gcd' in l)][:2])
PY
ls /tmp/lab/err | rg 'stripe|overprint|xsl|xpath' | head -8; tail -n 3 /tmp/lab/logs/pack | cut -c1-200