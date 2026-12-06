cd /work/forge && cat > /tmp/qtest.py <<'EOF'
import sys, time, json, ast
sys.path.insert(0, '/work/forge')
from common import *
from api import ask
import finalize
s = sys.argv[1]
pub = (R / 'cand' / s / 'environment/work/model.py').read_text(); code = finalize.body_of(pub); old = ast.get_docstring(ast.parse(pub)) or ''
t = time.time()
txt, fin, u = ask(finalize.WRITE, 'OLD DRAFT DESCRIPTION (may be inaccurate):\n' + old + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```\n\nWrite the new description now.', engine='q', thinking=False, max_tokens=1600, temperature=0.3)
print('WRITE', fin, u, round(time.time() - t, 1)); print(txt)
t = time.time()
a, fin, u = ask(finalize.CHECK, 'TICKET:\n' + txt.strip() + '\n\nNORMATIVE CODE:\n```python\n' + code + '\n```', engine='q', thinking=True, max_tokens=7000, temperature=0.2)
print('AUDIT', fin, u, round(time.time() - t, 1)); print(a)
EOF
(nohup python3 /tmp/qtest.py zone-pick-reallocation > logs/qtest.log 2>&1 &); sleep 50; cat logs/qtest.log | cut -c1-1500; grep -c "^SPEC " logs/spec2.log