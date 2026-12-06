cd /work/forge && python3 - <<'EOF'
s=open('api.py').read()
i=s.index('def strip_fences')
s=s[:i]+'''def strip_fences(t):
    t = t.strip()
    m = re.search(r"```(?:python|py|json|postscript|ps)?[ \\t]*\\n(.*?)\\n```", t, re.S)
    if m: return m.group(1) + "\\n"
    if t.startswith("```"):
        t = t.split("\\n", 1)[1] if "\\n" in t else ""
    if t.rstrip().endswith("```"):
        t = t.rstrip()[:-3]
    return t
'''
open('api.py','w').write(s)
EOF
nohup python3 sedlane.py briefs/sed1.txt 0 700 140 > logs/sed1.log 2>&1 &
sleep 1; cat cand/snmp-community-deferred/instruction.md | head -30 | cut -c1-600; echo; head -50 cand/snmp-community-deferred/environment/work/model.py