cd /work/forge && python3 - <<'EOF'
import re
p='/work/forge/assemble.py'; s=open(p).read()
a=s.index('def admitted_final'); b=s.index("NDF = R / 'neardup_all.jsonl'")
s=s[:a]+'''def admitted_final(names, workers=48):
    led = admit.ledger(); hs = {n: admit.thash(R / 'final' / n) for n in names}
    need = [n for n in names if (n, hs[n]) not in led]
    if need: led = admit.run(need, workers, R / 'final')
    return [n for n in names if led.get((n, hs[n]), {}).get('admitted')]
'''+s[b:]
open(p,'w').write(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/assemble.py').read())" && grep -c "^SPEC " logs/spec2.log; grep "^SPECERR" logs/spec2.log | head -3; tail -2 logs/adm_ps1.log | cut -c1-300; curl -s localhost:8002/metrics | grep -E "num_requests_(running|waiting)\{"; grep -c "^PS " logs/ps1.log; date