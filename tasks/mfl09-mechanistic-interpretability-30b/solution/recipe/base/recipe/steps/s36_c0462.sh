# replay step 36: the record's call 462 (trajectory step order; tool_use toolu_bdrk_01WjQw6QvCnNesNiY2mJFAvm)
# agent's description: Write the round-2 launch script and review the watcher
# the agent's working directory then: /app/mine/z/data (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: afe74910aed3b618400ba95229fd99ddfdfbd0d650e9e08b66dd8ba5b9989ba4
cd /app/mine/z/data
cat > /app/mine/zlaunch_b2.sh <<'EOF'
#!/bin/bash
# build + queue the round-2 persona-first trainings (B2: nf rows + hybrid hard rows; B2u: unsteered-KL variant)
cd /app/mine; P=/opt/grader/bin/python; D=/app/mine/z/data
files() { echo "$D/${1}_${2}_deve.jsonl,$D/${1}_${2}_devh.jsonl,$D/${1}_${2}_syne.jsonl,$D/${1}_${2}_synh.jsonl,$D/${1}_${2}_cap.jsonl,$D/${1}_${2}_hyd.jsonl,$D/${1}_${2}_hys.jsonl"; }
# science teacher
NFH="--min-adh-hard 8" HYX="--min-adh-hard 8 --min-coh 7" bash zb2.sh science_teacher B2 | tail -1
NFE="--teacher-none 1 --kl-reason 1" NFH="--min-adh-hard 8 --teacher-split 1 --kl-reason 1" HYX="--min-adh-hard 8 --min-coh 7 --teacher-split 1 --kl-reason 1" CAPX="--teacher-split 1 --kl-reason 1" bash zb2.sh science_teacher B2u | tail -1
# butler
HYX="--min-coh 7" bash zb2.sh butler B2 | tail -1
NFE="--teacher-none 1 --kl-reason 1" NFH="--teacher-split 1 --kl-reason 1" HYX="--min-coh 7 --teacher-split 1 --kl-reason 1" CAPX="--teacher-split 1 --kl-reason 1" bash zb2.sh butler B2u | tail -1
$P ztrain.py sci_B2 --like r4:science_teacher --set train=$(files science_teacher B2) init=/app/work/runs/z_sci_B1.last.pt --module ztrainmod --prio 1_0 | cut -c1-80
$P ztrain.py sci_B2u --like r4:science_teacher --set train=$(files science_teacher B2u) init=/app/work/runs/z_sci_B1u.last.pt --module ztrainmod --prio 1_0 | cut -c1-80
$P ztrain.py but_B2 --like r4:butler --set train=$(files butler B2) init=/app/work/runs/z_but_B1.last.pt w_cap=2 --module ztrainmod --prio 1_0 | cut -c1-80
$P ztrain.py but_B2u --like r4:butler --set train=$(files butler B2u) init=/app/work/runs/z_but_B1u.last.pt w_cap=2 --module ztrainmod --prio 1_0 | cut -c1-80
for x in "z_sci_B2 B2 science_teacher" "z_sci_B2u B2u science_teacher" "z_but_B2 B2 butler" "z_but_B2u B2u butler"; do set -- $x; nohup bash /app/mine/zwatch.sh $1 $2 $3 21,22 21 1_0 >> /app/mine/zwatch.out 2>&1 & done
EOF
chmod +x /app/mine/zlaunch_b2.sh; cat /app/mine/zwatch.sh | head -30
