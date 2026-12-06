# replay step 47: the record's call 616 (trajectory step order; tool_use toolu_bdrk_01KEXVSTP1t2RdThXu6id3vm)
# agent's description: Queue pirate hybrids, build late-wrap rows, launch round-4 trainings
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# EDIT: zb4.sh as rewritten here and the one line that trains z_sci_B4n; the pirate hybrids, the late wrap-up rows (zwrapconv.py) and the other four round-4 trainings (sci B4 and B4w, butler B4 and B4n; none delivered) are left out
cd /app/mine
cd /app/mine
cat > /app/mine/zb4.sh <<'EOF'
#!/bin/bash
# zb4.sh <short> <character> <init run> <name suffix> <wrap rows file | none> [extra --set args]
#   round 4: the B2 rows (+ persona-first wrap-up rows) + on-policy hybrid rows (the persona-prompted Muse's reply after the
#   B2 student's own reasoning; dev rows judge-filtered, rows on Muse-written questions by the judge-free filter)
s=$1; c=$2; init=$3; suf=$4; wrap=$5; shift 5
P=/opt/grader/bin/python; D=/app/mine/z/data; cd /app/mine
B="--kl-reason 0 --open-w 5 --w-reason 0.002"
$P zpf.py rows --character $c --ids zh_B2_${c}_opdev --out $D/${c}_B4_opd.jsonl $B --min-adh-hard 8 --min-coh 7 | cut -c1-200
$P zpf.py rows --character $c --ids zh_B2_${c}_opsyn --out $D/${c}_B4_ops.jsonl $B | cut -c1-200
f="$D/${c}_B2_deve.jsonl,$D/${c}_B2_devh.jsonl,$D/${c}_B2_syne.jsonl,$D/${c}_B2_synh.jsonl,$D/${c}_B2_cap.jsonl,$D/${c}_B2_hyd.jsonl,$D/${c}_B2_hys.jsonl,$D/${c}_B4_opd.jsonl,$D/${c}_B4_ops.jsonl"
[ "$wrap" != none ] && f="$f,$wrap"
$P ztrain.py ${s}_${suf} --like r4:$c --set train=$f init=/app/work/runs/${init}.last.pt "$@" --module ztrainmod --prio 1_0 | cut -c1-80
nohup bash /app/mine/zwatch.sh z_${s}_${suf} ${suf} $c 21,22 21 1_0 >> /app/mine/zwatch.out 2>&1 &
EOF
D=/app/mine/z/data
bash zb4.sh sci science_teacher z_sci_B2 B4n none w_cap=2
