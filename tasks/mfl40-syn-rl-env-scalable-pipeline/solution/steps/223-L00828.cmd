cd /work/forge && python3 - <<'EOF'
import pathlib
R = pathlib.Path('/work/forge')
p = R / 'assemble.py'; s = p.read_text()
n0 = s.count("R / 'final'")
s = s.replace("R / 'final'", "R / FIN").replace("R / ('finalU' if n in UN else 'final') / n", "R / ('finalU' if n in UN else FIN) / n")
a = "KMIN = int(os.environ.get('KMIN', '20')); COV = 0.9\n"; assert s.count(a) == 1
s = s.replace(a, a + "FIN = 'final3'   # final folders with the 02:54 I/O contract (limits sentence, sed version assertion); 'final' holds the earlier contract\n")
p.write_text(s); print('assemble', n0)
p = R / 'finalize.py'; s = p.read_text()
a = "dst = R / ('finalU' if unaud else 'final') / s;"; assert s.count(a) == 1
s = s.replace(a, "dst = R / ('finalU' if unaud else 'final3') / s;"); p.write_text(s)
p = R / 'stats.py'; s = p.read_text(); print('stats final refs', s.count("final/"))
EOF
mkdir -p final3 && python3 -c "import ast;[ast.parse(open('/work/forge/'+f).read()) for f in ('assemble.py','finalize.py')];print('ok')" && grep -n "FIN\b" assemble.py | cut -c1-170 | head -12
ADMW=96 nohup python3 assemble.py publish > logs/asm3.log 2>&1 &
sleep 30; cat /work/forge/logs/asm3.log | cut -c1-200; ls /work/forge/final3 | wc -l; date -u +%H:%M:%S