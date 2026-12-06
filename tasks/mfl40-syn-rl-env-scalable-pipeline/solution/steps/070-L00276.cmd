cd /work/forge && pkill -f "finalize.py /tmp/spec1.txt"; sleep 1; python3 - <<'EOF'
s=open('/work/forge/finalize.py').read()
s=s.replace("thinking=True, budget=7000, max_tokens=10000, temperature=0.2)","thinking=True, budget=2500, max_tokens=5500, temperature=0.2)")
s=s.replace("'\\n```\\n\\nWrite the new description now.', thinking=True, budget=6000, max_tokens=9000, temperature=0.3)","'\\n```\\n\\nWrite the new description now.', thinking=False, max_tokens=1600, temperature=0.3)")
s=s.replace("'\\n```', thinking=True, budget=6000, max_tokens=9000, temperature=0.2)\n            tk2","'\\n```', thinking=False, max_tokens=1600, temperature=0.2)\n            tk2")
open('/work/forge/finalize.py','w').write(s)
EOF
grep -c "thinking=False" finalize.py; grep -c "budget=2500" finalize.py; ls ticket 2>/dev/null | wc -l; ls spec 2>/dev/null | wc -l; nohup python3 finalize.py /tmp/spec1.txt 60 > logs/spec1.log 2>&1 &
sleep 45; cd /work/forge; grep -c "^SPEC " logs/spec1.log; grep -c SPECERR logs/spec1.log; tail -3 logs/spec1.log | cut -c1-200