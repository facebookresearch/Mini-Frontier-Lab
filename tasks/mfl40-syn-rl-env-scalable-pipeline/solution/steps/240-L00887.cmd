cd /work/forge && python3 - <<'EOF'
import pathlib
p = pathlib.Path('/work/forge/assemble.py'); s = p.read_text()
a = "    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], [n for n in adm if fc(n) != 'clean'], un]);"
assert s.count(a) == 1
b = """    def sp(n):
        j = json.loads((R / 'spec' / (n + '.json')).read_text()); return (j.get('method') or 'A'), len(j['false'])
    weakA = [n for n in adm if fc(n) != 'clean' and not n.startswith('ps-') and sp(n)[0] == 'A']   # trimmed draft-based sed tickets: last
    trimmed = [n for n in adm if fc(n) != 'clean' and n not in set(weakA)]
    t1 = [n for n in trimmed if sp(n)[1] == 1]; t2 = [n for n in trimmed if sp(n)[1] > 1]
    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], t1, t2, un, weakA]);"""
s = s.replace(a, b); p.write_text(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/assemble.py').read());print('ok')"; date -u +%H:%M:%S; tail -1 logs/asm3.log | cut -c1-200; b=$(ls -t adm | grep '^b' | head -1); cut -c1-200 adm/$b/check_results/summary.json 2>/dev/null | tr '\n' ' '; echo; cat logs/ndwide1.log | tail -2