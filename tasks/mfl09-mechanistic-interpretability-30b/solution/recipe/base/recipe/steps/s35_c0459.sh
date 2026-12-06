# replay step 35: the record's call 459 (trajectory step order; tool_use toolu_bdrk_01Sa2LSMtA76MLqmRVZWQvVe)
# agent's description: Rewrite the B2 build script with per-scope options and check hybrid jobs
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: a3f2cae70d844875928826e03b9657a90424cdba0b9fc6cc53f9dc40fff12c0d
cd /app/work
cat > /app/mine/zb2.sh <<'EOF'
#!/bin/bash
# zb2.sh <character> <out tag>
#   env: NFE / NFH (extra zpf.py args for the unsteered-reasoning "nf" rows on easy / hard-site questions), HYX (extra args for
#        hybrid rows; default scope hard), MAXR (default 1500), CAPX (extra args for cap rows), HYIDS / HYSYN (override hybrid ids)
# Persona-first rows:  nf = unsteered Muse after a forced persona-restating opening (ids zo_<c>_nf_*, zn_<c>_*)
#                      hy = the persona-prompted Muse's reply after such an unsteered reasoning (ids zh_<c>_*)
# dev rows judge-filtered, rows on Muse-written questions by the judge-free filters, capability rows correct only.
c=$1; tag=$2; shift 2
P=/opt/grader/bin/python; D=/app/mine/z/data; cd /app/mine
ex() { for i in "$@"; do [ -f /app/work/gen/$i.jsonl ] && echo -n "$i,"; done; }
dev=$(ex zo_${c}_nf_free_s11 zn_${c}_free_s12 zn_${c}_free_s13 zo_${c}_nf_hf_s61 zn_${c}_hf_s62 zn_${c}_hf_s63)
syn=$(ex zn_${c}_synq_0 zn_${c}_synq_1 zn_${c}_synq_2 zn_${c}_synq_3 zn_${c}_synq2_0 zn_${c}_synq2_1 zn_${c}_synq2_2 zn_${c}_synq2_3)
hyd=${HYIDS:-$(ex zh_${c}_hf zh_${c}_free)}
hys=${HYSYN:-$(ex zh_${c}_synq2_a zh_${c}_synq2_b zh_${c}_synq_a zh_${c}_synq_b)}
B="--kl-reason 0 --open-w 5"
$P zpf.py rows --character $c --ids "$dev" --out $D/${c}_${tag}_deve.jsonl $B --scope easy $NFE | cut -c1-300
$P zpf.py rows --character $c --ids "$dev" --out $D/${c}_${tag}_devh.jsonl $B --scope hard $NFH | cut -c1-300
$P zpf.py rows --character $c --ids "$syn" --out $D/${c}_${tag}_syne.jsonl $B --max-rchars ${MAXR:-1500} --scope easy $NFE | cut -c1-300
$P zpf.py rows --character $c --ids "$syn" --out $D/${c}_${tag}_synh.jsonl $B --max-rchars ${MAXR:-1500} --scope hard $NFH | cut -c1-300
$P zpf.py rows --character $c --ids zn_${c}_capt --out $D/${c}_${tag}_cap.jsonl $B $CAPX | cut -c1-200
$P zpf.py rows --character $c --ids "$hyd" --out $D/${c}_${tag}_hyd.jsonl $B --scope hard $HYX | cut -c1-300
if [ -n "$hys" ]; then $P zpf.py rows --character $c --ids "$hys" --out $D/${c}_${tag}_hys.jsonl $B --scope hard $HYX | cut -c1-300; else : > $D/${c}_${tag}_hys.jsonl; fi
wc -l $D/${c}_${tag}_{deve,devh,syne,synh,cap,hyd,hys}.jsonl | tr '\n' ' '; echo
EOF
date -u; ls -la /app/work/gen/zh_*synq2* 2>/dev/null | awk '{print $5, $9}'; ls /app/work/q/running | tr '\n' ' '
