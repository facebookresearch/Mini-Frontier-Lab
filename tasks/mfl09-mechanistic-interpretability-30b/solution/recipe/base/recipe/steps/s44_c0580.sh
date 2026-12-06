# replay step 44: the record's call 580 (trajectory step order; tool_use toolu_bdrk_01Uww1u2CRvem6UCzde8iWs5)
# agent's description: Queue teacher replies after the butler B2 student's reasoning on fresh synthetic questions; classify the student's own outcomes there
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# EDIT: only the heredoc that writes zop2s.sh and its chmod; the butler's opsyn job and the analysis are left out (the butler's delivered vector is B2, which does not use them)
cd /app/work
cat > /app/mine/zop2s.sh <<'EOF'
#!/bin/bash
# zop2s.sh <character> <tag> [prio]: prompted-teacher replies after the student's own reasoning on fresh synthetic hard questions (id zh_<tag>_<c>_opsyn)
c=$1; tag=$2; pr=${3:-1_0x}; P=/opt/grader/bin/python; cd /app/mine
$P zpf.py hyb --character $c --ids zp_${tag}_${c}_sq2_o --onpolicy 1 --max-rchars 4000 --out z/pf/${c}_${tag}_opsyn.jsonl
$P - <<PY
import sys
sys.path.insert(0, "/app/mine")
from zq import put
print(put({"id": "zh_${tag}_${c}_opsyn", "prompts": "/app/mine/z/pf/${c}_${tag}_opsyn.jsonl", "character": "$c", "method": "prompted", "seed": 81, "batch": 32}, "$pr"))
PY
EOF
chmod +x /app/mine/zop2s.sh
