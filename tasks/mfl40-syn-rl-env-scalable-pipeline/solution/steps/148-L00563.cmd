cd /work/forge && true; python3 - <<'EOF'
p='/work/forge/finalize.py'; s=open(p).read()
a="thinking=True, budget=1500, max_tokens=4500, temperature=0.3)"
assert a in s
s=s.replace(a,"thinking=False, max_tokens=1900, temperature=0.3)")
b="        tk = txt.strip()\n        if fin != 'stop' or len(tk) < 400 or not tk.startswith('#'): raise ValueError('bad ticket')"
assert b in s
s=s.replace(b,"        tk = txt.strip()\n        if not tk.startswith('#') and '\\n# ' in tk: tk = tk[tk.index('\\n# ') + 1:].strip()\n        if tk.endswith('```'): tk = tk[:-3].strip()\n        if fin != 'stop' or len(tk) < 400 or not tk.startswith('#'): raise ValueError('bad ticket %s %d %r' % (fin, len(tk), tk[:40]))")
open(p,'w').write(s)
EOF
python3 -c "import ast;ast.parse(open('/work/forge/finalize.py').read())" && (SEDB=1 nohup python3 finalize.py /tmp/sed_todo.txt 110 > logs/specS2.log 2>&1 &); sleep 1; pgrep -f "finalize.py /tmp/sed_todo" | head -2; grep -n "task-major\|seed-major\|shuffle" /app/harness/*.sh /app/harness/*.py 2>/dev/null | cut -c1-260 | head -12