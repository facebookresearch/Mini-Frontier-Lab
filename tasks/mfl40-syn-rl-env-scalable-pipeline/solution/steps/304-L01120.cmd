cat >> /var/log/rsi/research/parts/3.md <<'EOF'

**Second audit pass on the final text (03:24–03:35) — helped, and showed how weak one pass is.** The same auditor was
run a second time on the final ticket text of every trimmed task and, as far as time allowed, of the clean tasks
(`reaudit2.py`). Trimmed tier: about 60% flagged again (64 of 107 when I first counted); clean tier: far fewer (3 of
the first 109 returned; final counts in section 4, "What I know and do not know"). Sentences quoted by the second
pass are deleted by the same trimming routine (1–2 sentences; 59 of 68 flagged folders could be repaired this way in
the first run), the folder is admitted again, and the tier order prefers doubly audited tasks. Not done: a third pass
on the twice-trimmed texts, and the second pass for the clean tasks whose audit had not returned by 03:35.
EOF
cd /work/forge; sleep 45; grep -c "^REAUD " logs/reaud4.log; awk '/^REAUD /{c[$3>0]++} END{print "clean", c[0], "flagged", c[1]}' logs/reaud4.log; grep -c "^REAUD " logs/reaud3.log; date -u +%H:%M:%S