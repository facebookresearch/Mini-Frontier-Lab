cd /work/forge && P=$(ls -d cand/ps-* | sed -n 5p); python3 - $P/tests/model.py cand/snmp-community-deferred/tests/model.py <<'EOF'
import ast,sys
for p in sys.argv[1:]:
    t=ast.parse(open(p).read())
    print(p)
    for n in t.body:
        if isinstance(n,ast.FunctionDef): print('  def',n.name,n.end_lineno-n.lineno+1)
        else: print('  ',type(n).__name__, n.lineno)
EOF
sed -n '1,60p' $P/tests/model.py | cut -c1-160