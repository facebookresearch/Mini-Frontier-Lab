cd /work/forge && date -u +%H:%M:%S && tail -c 600 logs/asm3.log; echo; ls final3 | wc -l; ls spec | wc -l; ls /app/output/tasks | wc -l; grep -n "text\[:-1\]\|split('\\\\n')\|def rewrite" cand/page-number-accumulation/environment/work/model.py | head; python3 - <<'EOF'
import sys; sys.path.insert(0,'/work/forge')
import sedlane; print(sedlane.SEDIO)
EOF
grep -l "text\[:-1\].split" cand/*/environment/work/model.py | wc -l; ls -d cand/* | grep -vc '/ps-'