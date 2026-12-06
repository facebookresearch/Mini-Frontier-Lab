cd /work/forge && mkdir -p trim2done && python3 - <<'EOF'
p = 'assemble.py'; s = open(p).read()
old = "def build_all(names, workers=32):"
assert old in s
s = s.replace(old, '''T0 = time.time()   # second-audit results that arrive after the start of this run are ignored by this run
def ra_file(n):
    q = R / 'reaud' / (n + '.json'); return q if q.exists() and q.stat().st_mtime <= T0 else None
def need2(n):   # the second audit flagged sentences and the folder has not been rebuilt since
    q = ra_file(n); return bool(q and json.loads(q.read_text())['false'] and not (R / 'trim2done' / (n + '.txt')).exists())
def build_all(names, workers=32):''', 1)
old = "(n.startswith('ps-') or (R / 'lastfix' / (n + '.txt')).exists())"
assert old in s
s = s.replace(old, old + " and not need2(n)")
old = "    with F.ThreadPoolExecutor(workers) as ex: list(ex.map(safe, todo))\n    return [n for n in names if cur(n)]"
assert old in s
s = s.replace(old, '''    def go(n):
        r = safe(n)
        if ra_file(n): wr(R / 'trim2done' / (n + '.txt'), '1')
        return r
    with F.ThreadPoolExecutor(workers) as ex: list(ex.map(go, todo))
    return [n for n in names if cur(n)]''')
old = "        q = R / 'reaud' / (n + '.json'); return len(json.loads(q.read_text())['false']) if q.exists() else None"
assert old in s
s = s.replace(old, "        q = ra_file(n); return len(json.loads(q.read_text())['false']) if q else None")
open(p, 'w').write(s)
EOF
grep -n "^import\|^from" assemble.py | head -5; python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import assemble as A; print('IMPORT_OK', sum(A.need2(n) for n in A.eligible()))"; date -u +%H:%M:%S