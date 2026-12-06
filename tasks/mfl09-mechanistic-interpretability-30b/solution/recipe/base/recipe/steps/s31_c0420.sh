# replay step 31: the record's call 420 (trajectory step order; tool_use toolu_bdrk_01KgjJ3rVYCV5tkYJSXxzZfx)
# agent's description: Add the split-teacher flag to the row builder and show the build script
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: e267a5ae64c42b199bc575044c5aae17ab3f28d9a0d8ffff405be34a54f4485f
cd /app/mine
cd /app/mine; /opt/grader/bin/python - <<'EOF'
p = "/app/mine/zpf.py"
s = open(p).read()
old = '''ap.add_argument("--teacher-none", type=int, default=0, help="1: the KL teacher of these rows is unsteered Muse (no system prompt)")
'''
new = old + '''ap.add_argument("--teacher-split", type=int, default=0, help="1: KL teacher = unsteered Muse on the reasoning, persona-prompted Muse on the reply")
'''
assert old in s
s = s.replace(old, new)
old = '''            if a.teacher_none:
                row["teacher_none"] = 1
'''
new = old + '''            if a.teacher_split:
                row["teacher_split"] = 1
'''
assert old in s
s = s.replace(old, new)
open(p, "w").write(s)
EOF
sed -n 20,40p zpf.py; cat zb1.sh
