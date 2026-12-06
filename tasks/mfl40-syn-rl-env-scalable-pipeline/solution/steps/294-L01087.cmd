cd /work/forge && python3 - <<'EOF'
p = 'reaudit2.py'; s = open(p).read()
old = "(R / 'fincat' / (p.name + '.txt')).read_text().strip() != 'clean' and not"
assert old in s
s = s.replace(old, "((R / 'fincat' / (p.name + '.txt')).read_text().strip() == 'clean') == (len(sys.argv) > 2 and sys.argv[2] == 'clean') and not")
open(p, 'w').write(s)
EOF
(nohup python3 reaudit2.py 250 clean > logs/reaud4.log 2>&1 &); sleep 2; head -1 logs/reaud4.log; date -u +%H:%M:%S