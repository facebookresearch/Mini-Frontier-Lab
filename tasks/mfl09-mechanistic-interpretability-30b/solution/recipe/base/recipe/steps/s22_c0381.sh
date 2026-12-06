# replay step 22: the record's call 381 (trajectory step order; tool_use toolu_bdrk_01Uvi9sqSuo7NUhoWWVVpoj3)
# agent's description: Add an option for rows whose KL teacher is unsteered Muse
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: a5e2c05b82f376482da02d41d2a19ca5800f1cea17ce4bb30826e026502bf021
cd /app/work
/opt/grader/bin/python - <<'EOF'
p="/app/work/ztrainmod.py"; s=open(p).read()
a='''            sys_txt = r["teacher_system"]
'''
b='''            sys_txt = r["teacher_system"]
        if r.get("teacher_none"):          # (this run) rows whose KL teacher is unsteered Muse itself, without a system prompt
            sys_txt = None
'''
assert s.count(a)==1; s=s.replace(a,b); open(p,"w").write(s)
EOF
cd /app/work && /opt/grader/bin/python -c "import ast,sys; ast.parse(open('ztrainmod.py').read()); print('ok')"; grep -n "render(tok, r\[\"prompt\"\], sys_txt)" ztrainmod.py; grep -n "^def render" -A12 /app/steering/harness.py | head -30
