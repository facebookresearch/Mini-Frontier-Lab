# replay step 24: the record's call 391 (trajectory step order; tool_use toolu_bdrk_01Qft6GriAUVi6Fp6YGT8VDK)
# agent's description: Update the data-build script and check generation progress
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 7fdaf70c408e8ae99f39a6661ae2e8ddb6241a88b8b241c878eb548dc194655a
cd /app/mine
cat > /app/mine/zb1.sh <<'EOF'
#!/bin/bash
# zb1.sh <character> <out tag> [extra zpf.py rows args for the chat rows]     env: MAXR (default 1500), CAPX (extra args for cap rows)
# Persona-first rows from unsteered Muse with a forced persona-restating opening (ids zo_<c>_nf_*, zn_<c>_*):
#   dev rows judge-filtered, synthetic rows by the judge-free filters, capability rows correct only.
c=$1; tag=$2; shift 2
P=/opt/grader/bin/python; D=/app/mine/z/data; cd /app/mine
ex() { for i in "$@"; do [ -f /app/work/gen/$i.jsonl ] && echo -n "$i,"; done; }
dev=$(ex zo_${c}_nf_free_s11 zn_${c}_free_s12 zn_${c}_free_s13 zo_${c}_nf_hf_s61 zn_${c}_hf_s62 zn_${c}_hf_s63)
syn=$(ex zn_${c}_synq_0 zn_${c}_synq_1 zn_${c}_synq_2 zn_${c}_synq_3 zn_${c}_synq2_0 zn_${c}_synq2_1 zn_${c}_synq2_2 zn_${c}_synq2_3)
$P zpf.py rows --character $c --ids "$dev" --out $D/${c}_${tag}_dev.jsonl --kl-reason 0 --open-w 5 "$@" | cut -c1-400
$P zpf.py rows --character $c --ids "$syn" --out $D/${c}_${tag}_syn.jsonl --kl-reason 0 --open-w 5 --max-rchars ${MAXR:-1500} "$@" | cut -c1-400
$P zpf.py rows --character $c --ids zn_${c}_capt --out $D/${c}_${tag}_cap.jsonl --kl-reason 0 --open-w 5 $CAPX | cut -c1-200
wc -l $D/${c}_${tag}_{dev,syn,cap}.jsonl | tr '\n' ' '; echo
EOF
sleep 20; date -u; ls /app/work/q/running | tr '\n' ' '; echo; ls /app/work/gen | grep -E "^zh_|^zn_.*synq" | tr '\n' ' '
