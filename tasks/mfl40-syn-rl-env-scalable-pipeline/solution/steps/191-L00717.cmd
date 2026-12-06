cd /work/forge && python3 - <<'EOF'
import pathlib
p = pathlib.Path('assemble.py'); s = p.read_text()
a = "    chosen, dropped = select([adm, un]);"
assert s.count(a) == 1
s = s.replace(a, "    fc = lambda n: (R / 'fincat' / (n + '.txt')).read_text().strip()\n    chosen, dropped = select([[n for n in adm if fc(n) == 'clean'], [n for n in adm if fc(n) != 'clean'], un]);")
p.write_text(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/assemble.py').read());print('ok')"; date -u +%H:%M:%S; grep -c "^TICKETU " logs/wo1.log; grep -c TICKETUERR logs/wo1.log; for f in specP1 specP2 specS2 specS3; do echo $f $(grep -c "^SPEC " logs/$f.log) $(grep -c "^SPECERR" logs/$f.log); done; ls spec | wc -l