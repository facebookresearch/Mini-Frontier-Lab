# replay step 40: the record's call 514 (trajectory step order; tool_use toolu_bdrk_01E1ojFajkKoeFoUGen1H95f)
# agent's description: Write the on-policy sampling helper script and check training progress
# the agent's working directory then: /app/work/q/done (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 57f52c3da4ee42d772b6ec7287a50ccb514d1e13906aa0e045851c8026304ca1
cd /app/work/q/done
cat > /app/mine/zop.sh <<'EOF'
#!/bin/bash
# zop.sh 1 <character> <tag> <vec.pt> [prio]   : on-policy samples of a student (no prompt, vectors) on dev_free, hard dev x5 and fresh hard synthetic questions
# zop.sh 2 <character> <tag> [prio]            : persona-prompted teacher replies after the student's own (opening-first) reasoning  (ids zh_<tag>_<c>_op{dev,syn})
st=$1; c=$2; tag=$3; P=/opt/grader/bin/python; cd /app/mine
if [ "$st" = 1 ]; then
  vec=$4; pr=${5:-1_0}
  $P - <<PY
import sys
sys.path.insert(0, "/app/mine")
from zq import put
c, tag, vec, pr = "$c", "$tag", "$vec", "$pr"
for i, p, s, ex in [(f"zp_{tag}_{c}_hf_s72", "/app/work/data/hardfree_x5.jsonl", 72, {}), (f"zp_{tag}_{c}_free_s71", "/app/dev/dev_free.jsonl", 71, {}),
                    (f"zp_{tag}_{c}_synq2_o", "/app/work/data/synq2_prompts.jsonl", 73, {"offset": 512, "n": 192})]:
    print(put(dict({"id": i, "prompts": p, "character": c, "method": "pt", "vec_file": vec, "seed": s, "batch": 128}, **ex), pr))
PY
else
  pr=${4:-1_0}
  $P zpf.py hyb --character $c --ids zp_${tag}_${c}_hf_s72,zp_${tag}_${c}_free_s71 --onpolicy 1 --out z/pf/${c}_${tag}_opdev.jsonl
  $P zpf.py hyb --character $c --ids zp_${tag}_${c}_synq2_o --onpolicy 1 --max-rchars 4000 --out z/pf/${c}_${tag}_opsyn.jsonl
  $P - <<PY
import sys
sys.path.insert(0, "/app/mine")
from zq import put
c, tag, pr = "$c", "$tag", "$pr"
for k in ("opdev", "opsyn"):
    print(put({"id": f"zh_{tag}_{c}_{k}", "prompts": f"/app/mine/z/pf/{c}_{tag}_{k}.jsonl", "character": c, "method": "prompted", "seed": 81, "batch": 32}, pr))
PY
fi
EOF
chmod +x /app/mine/zop.sh; sleep 50; date -u; for r in z_sci_B2 z_sci_B2u z_but_B2 z_but_B2s; do echo "$r: $(tail -1 /app/work/runs/$r.log 2>/dev/null | cut -c1-110)"; done
