cd /work/forge && python3 - <<'EOF'
p = 'copycode.sh'; s = open(p).read()
s = s.replace("cp -f *.py *.prompt press_prompt psruntime.frag areas.txt copycode.sh $D/ 2>/dev/null", "cp -f *.py *.prompt press_prompt psruntime.frag areas.txt copycode.sh finish.sh $D/ 2>/dev/null")
old = "8. `wholejudge.py` - whole-task check in the spirit of the grader's quality judge (one call reads every file)."
assert old in s
s = s.replace(old, old + '''
   It surfaced the systematic "all lines except the last line" misreading in sed tickets; `lastline.py` removes that
   clause by program (called from `final_folder()`).
8a. `reaudit.py`, `reaudit2.py` - second audit pass on the final ticket text; `final_folder()` deletes the 1-2
   sentences it quotes (`trim2/` marker) and `assemble.py` rebuilds, re-admits and re-tiers those folders
   (clean+reaudited-clean, clean+reaudit-flags-deleted, clean, trimmed+..., last: re-audit-flagged, draft-based).
   `ndwide.py` - wider near-duplicate screen (8 neighbours, lower threshold).''')
old = "generated tables.\nEOT"
assert old in s
s = s.replace(old, "generated tables; `mk4b.py` writes the closing part of section 4 from the final delivery; `verify_final.py` re-checks\n/app/output/tasks independently (ledger record at the exact hash, limits, contract); `finish.sh` runs the last three.\nEOT")
open(p, 'w').write(s)
EOF
./copycode.sh | tail -n 1; ls /var/log/rsi/research/code | wc -l; ls /var/log/rsi/research/code | grep -c -E "finish.sh|lastline.py|reaudit2.py|verify_final.py|mk4b.py"; date -u +%H:%M:%S