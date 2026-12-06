cd /work/forge && python3 /tmp/iopatch.py && python3 - <<'EOF'
import pathlib
p = pathlib.Path('/work/forge/assemble.py'); s = p.read_text()
for a, b in (("adm = admitted_final(built);", "adm = admitted_final(built, int(os.environ.get('ADMW', '48')));"),
             ("un = unaud.admitted_u(ub, 40);", "un = unaud.admitted_u(ub, int(os.environ.get('ADMW', '48')));")):
    assert s.count(a) == 1, a; s = s.replace(a, b)
p.write_text(s)
EOF
for f in assemble.py finalize.py sedlane.py pslane.py unaud.py; do python3 -c "import ast,sys;ast.parse(open('$f').read())" && echo ok $f; done; python3 -c "
import sedlane, pslane
i=sedlane.SEDIO.index('Each run'); print(sedlane.SEDIO[i-60:i+230]); j=pslane.PSIO.index('Each job is limited'); print(pslane.PSIO[j-80:j+260])"; tail -3 logs/asm2.log | cut -c1-200; date -u +%H:%M:%S