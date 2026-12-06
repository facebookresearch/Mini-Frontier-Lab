cd /var/log/rsi/research && python3 - <<'EOF'
p = 'parts/4a.md'; s = open(p).read()
a = s.index("**Tiers**"); b = s.index("**27B evidence for the delivered versions.**")
new = '''**Tiers.** The base category comes from the first audit (*clean*: no false statement, possibly after one model
fix; *trimmed*: the 1–3 sentences quoted as false were deleted by program), the suffix from the second audit of the
final text (clean / quoted sentences deleted / flagged and not repairable / not returned in time). Order of filling:
clean with a clean second audit; clean with the second audit's sentences deleted; clean with one audit only; trimmed
with a second audit (clean, or sentences deleted); trimmed with one audit only; re-audit-flagged; trimmed draft-based
sed tickets. sed tickets additionally went through `lastline.py` (removal of the "all lines except the last" clause).
No unaudited ticket and no draft ticket is in the final delivery: the 318 unaudited tickets written as a reserve
(`writeonly.py`) were not needed once more than 400 audited tasks were eligible, and the draft-ticket deliveries of
01:27 and 02:3x were replaced completely.

**Why 400 and not "only the best tier".** The grader may not reach every task in 18 h (27B attempts on these tasks
cost 35–90 min each here), in which case tasks compete for verdicts and a weak tier dilutes the count. Against that:
every delivered instruction was audited at least once, the tasks beyond the cap are the ones my checks rank lowest,
and I have no evidence about the grader's order or capacity. I kept the delivery at the cap and report the tiers so the
outcome can be read per tier.

'''
s = s[:a] + new + s[b:]
s = s.replace("6. near-duplicate screen; greedy selection, larger `killed` first.", "6. near-duplicate screen (TF-IDF of the ticket + code shingles → nearest pairs → DeepSeek verdict); greedy selection\n   tier by tier, larger `killed` first.")
open(p, 'w').write(s)
EOF
cat parts/5.md | cut -c1-420; tail -n 4 /work/forge/logs/asm7.log | cut -c1-300; date -u +%H:%M:%S