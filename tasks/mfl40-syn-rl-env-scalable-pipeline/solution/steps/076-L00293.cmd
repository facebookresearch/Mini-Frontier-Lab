cd /work/forge && cat > jobprofile.py <<'EOF'
"""Run inside the task image with the tests dir as cwd: print a structural profile of the hidden jobs (seed 714392)."""
import json, sys
sys.path.insert(0, '.')
import fixtures
def prof(vals):
    kinds = sorted({type(v).__name__ for v in vals}); out = []
    for k in kinds:
        vs = [v for v in vals if type(v).__name__ == k]
        if k == 'bool': out.append('boolean')
        elif k == 'NoneType': out.append('null')
        elif k == 'int': out.append('integer %d..%d' % (min(vs), max(vs)) if min(vs) != max(vs) else 'integer %d' % vs[0])
        elif k == 'str':
            d = sorted(set(vs))
            if len(d) <= 10 and all(len(x) <= 24 for x in d): out.append('string, one of ' + ', '.join(json.dumps(x) for x in d))
            else: out.append('string of %d..%d ASCII characters' % (min(map(len, vs)), max(map(len, vs))))
        elif k == 'list':
            n0, n1 = min(map(len, vs)), max(map(len, vs)); items = [x for v in vs for x in v]
            out.append(('array of %d..%d elements' % (n0, n1) if n0 != n1 else 'array of %d elements' % n0) + ((', each: ' + prof(items)) if items else ''))
        elif k == 'dict':
            keys = sorted({kk for v in vs for kk in v})
            parts = []
            for kk in keys:
                have = [v[kk] for v in vs if kk in v]
                parts.append(json.dumps(kk) + (' (optional)' if len(have) < len(vs) else '') + ': ' + prof(have))
            out.append('object {' + '; '.join(parts) + '}')
        else: raise ValueError('type ' + k)
    return ' or '.join(out)
jobs = [json.loads(json.dumps(j)) for j in fixtures.cases(714392)]
print(json.dumps({'n': len(jobs), 'profile': prof(jobs)}))
EOF
n=$(ls cand | grep '^ps-' | head -1); docker run --rm --network=none -v /work/forge/cand/$n/tests:/t:ro -v /work/forge/jobprofile.py:/jobprofile.py:ro -w /t -e PYTHONDONTWRITEBYTECODE=1 forge-press python3 /jobprofile.py | cut -c1-1500