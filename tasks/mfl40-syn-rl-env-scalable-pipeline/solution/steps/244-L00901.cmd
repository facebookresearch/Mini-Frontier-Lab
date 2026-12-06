cd /work/forge && python3 - <<'EOF'
import pathlib
p = pathlib.Path('/work/forge/assemble.py'); s = p.read_text()
a = """    t1 = [n for n in trimmed if sp(n)[1] == 1]; t2 = [n for n in trimmed if sp(n)[1] > 1]
    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], t1, t2, un, weakA]);"""
assert s.count(a) == 1
b = """    def ra(n):   # second audit of the trimmed ticket (reaudit.py): number of false statements, None = not re-audited
        q = R / 'reaud' / (n + '.json'); return len(json.loads(q.read_text())['false']) if q.exists() else None
    t0_ = [n for n in trimmed if ra(n) == 0]; bad = [n for n in trimmed if ra(n)]
    t1 = [n for n in trimmed if ra(n) is None and sp(n)[1] == 1]; t2 = [n for n in trimmed if ra(n) is None and sp(n)[1] > 1]
    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], t0_, t1, t2, un, bad, weakA]);"""
s = s.replace(a, b)
a = "    for n in chosen: cats[n] = 'unaudited' if n in UN else (R / 'fincat' / (n + '.txt')).read_text().strip()\n"
assert s.count(a) == 1
s = s.replace(a, "    for n in chosen: cats[n] = 'unaudited' if n in UN else fc(n) + ('' if fc(n) == 'clean' else {None: '', 0: '+reaudited-clean'}.get(ra(n), '+reaudit-flagged') + ('(draft-based)' if n in set(weakA) else ''))\n")
p.write_text(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/assemble.py').read());print('ok')"; date -u +%H:%M:%S; tail -1 logs/asm3.log | cut -c1-200; b=$(ls -t adm | grep '^b' | head -1); ls adm/$b/check_results/*/task.json 2>/dev/null | wc -l; cat logs/ndwide1.log | tail -2