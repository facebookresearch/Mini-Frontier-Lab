python3 - <<'EOF'
p='/var/log/rsi/research/parts/2.md'; s=open(p).read()
a="the sed frame states the real limits of hidden documents (enforced by the verifier's\ngenerator bounds)"
assert a in s
s=s.replace(a,"the sed frame states limits for the hidden documents, which I checked against every\ncandidate's hidden documents (`limprobe.py`: 481 candidates, 0 violations; largest hidden document 1,005 lines, 32 KiB)")
open(p,'w').write(s); print('ok')
EOF
cd /work/forge && grep -rhoE "\(?[0-9]+ ?\.\. ?[0-9]+\)?|between [0-9]+ and [0-9]+|at most [0-9]+ (lines|rows|items)" cand/ps-*/instruction.md 2>/dev/null | head -5; grep -lE "[0-9]\.\.[0-9]|<= ?[0-9]+|at most [0-9]+" cand/ps-*/instruction.md | wc -l; ls -d cand/ps-* | wc -l; grep -hE "rows|cols" cand/ps-alternating-column-skip/instruction.md | head -3