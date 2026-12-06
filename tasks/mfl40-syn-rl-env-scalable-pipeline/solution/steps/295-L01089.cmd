cd /work/forge && python3 - <<'EOF'
p = 'finalize.py'; s = open(p).read()
old = "    if not unaud and cat == 'trimmed' and q2.exists():"
assert old in s
s = s.replace(old, "    if not unaud and q2.exists():"); open(p, 'w').write(s)
p = 'assemble.py'; s = open(p).read()
old = "    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], t0_, t1, t2, un, bad, weakA])"
assert old in s
new = """    clean = [n for n in adm if fc(n) == 'clean']
    c0 = [n for n in clean if ra(n) == 0]; c2 = [n for n in clean if ra(n) and t2x(n)]; c1 = [n for n in clean if ra(n) is None]; cbad = [n for n in clean if ra(n) and not t2x(n)]
    chosen, dropped = select([c0, c2, c1, t0_, t1, t2, un, cbad + bad, weakA])"""
s = s.replace(old, new)
old = "fc(n) + ('' if fc(n) == 'clean' else ('+reaudited+trimmed-again'"
assert old in s
s = s.replace(old, "fc(n) + (('+reaudited+trimmed-again'")
open(p, 'w').write(s)
EOF
grep -n "for n in chosen: cats\[n\]" assemble.py | cut -c1-420; python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import finalize, assemble; print('IMPORT_OK')"; date -u +%H:%M:%S