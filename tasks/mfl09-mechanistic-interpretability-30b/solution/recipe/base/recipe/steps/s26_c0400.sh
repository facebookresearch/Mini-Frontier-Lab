# replay step 26: the record's call 400 (trajectory step order; tool_use toolu_bdrk_01SejwaGiaPcr95mc9vNZrox)
# agent's description: Build the forced-opening training sets and queue four trainings (two KL-teacher variants per character)
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# note: also builds and trains the B1u variants (not delivered; kept as written: call 472 needs z_sci_B1u)
# sha256 of the command text: e2276bac062b570a51d35e73acb243ad2c221a976f33b01d9b54917f69a25b97
cd /app/mine
cd /app/mine; bash zb1.sh butler B1 | tail -1; bash zb1.sh science_teacher B1 --min-adh-hard 8 | tail -1; CAPX="--teacher-none 1 --kl-reason 1.0" bash zb1.sh butler B1u --teacher-none 1 --kl-reason 1.0 | tail -1; CAPX="--teacher-none 1 --kl-reason 1.0" bash zb1.sh science_teacher B1u --min-adh-hard 8 --teacher-none 1 --kl-reason 1.0 | tail -1
head -c 400 z/data/butler_B1u_cap.jsonl | cut -c1-150; echo; /opt/grader/bin/python - <<'EOF'
import json
for f in ("butler_B1_dev","butler_B1u_dev","butler_B1u_cap","science_teacher_B1u_syn"):
    r=json.loads(open(f"/app/mine/z/data/{f}.jsonl").readline())
    print(f, {k:v for k,v in r.items() if k not in ("prompt","completion")})
EOF
D=/app/mine/z/data
for v in B1 B1u; do
/opt/grader/bin/python ztrain.py but_$v --like r4:butler --set train=$D/butler_${v}_dev.jsonl,$D/butler_${v}_syn.jsonl,$D/butler_${v}_cap.jsonl init=/app/work/runs/z_but_pA.last.pt --module ztrainmod --prio 1_0 | cut -c1-200
/opt/grader/bin/python ztrain.py sci_$v --like r4:science_teacher --set train=$D/science_teacher_${v}_dev.jsonl,$D/science_teacher_${v}_syn.jsonl,$D/science_teacher_${v}_cap.jsonl init=/app/work/runs/z_sci_pA.last.pt --module ztrainmod --prio 1_0 | cut -c1-200
done; date -u
