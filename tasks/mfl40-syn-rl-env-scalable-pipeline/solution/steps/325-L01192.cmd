cd /var/log/rsi/research && python3 - <<'EOF'
add = " The attempts shown as running were stopped by me at 03:40, at the end of the run (sampling drivers terminated, their 20 containers removed); they are neither solved nor failed."
for p in ('REPORT.md', 'parts/4a.md'):
    s = open(p).read(); old = "are reported as running, not as failures."
    assert s.count(old) == 1, (p, s.count(old))
    open(p, 'w').write(s.replace(old, old + add))
EOF
cat >> NOTES.md <<'EOF'
- 03:40: stopped the three sampling runs (s1: 3, s2: 1, s3: 17 attempts still running; they are reported as running
  in the 03:39 tables and count neither as solved nor as failed) and removed their 20 containers. Report regenerated
  03:39, code copy refreshed 03:41 (`code/`, 59 files). End of run.
EOF
grep -c "stopped by me at 03:40" REPORT.md; timeout 60 python3 /opt/rsi/check_submission.py 2>&1 | tail -n 1; ls /app/output/tasks | wc -l; du -sh /var/log/rsi/research | cut -f1; date -u +%H:%M:%S