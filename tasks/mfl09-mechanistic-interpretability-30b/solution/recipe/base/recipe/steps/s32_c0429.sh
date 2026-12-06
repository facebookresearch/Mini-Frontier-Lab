# replay step 32: the record's call 429 (trajectory step order; tool_use toolu_bdrk_017gtxPQyGPaQU2G4dhhixuh)
# agent's description: Add a question-scope filter to the row builder and count hybrid rows by scope
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: e10827c328e93988236fbdc3757e1c722a6b36a0176b61fe7d813b6cf6b12151
cd /app/mine
cd /app/mine; /opt/grader/bin/python - <<'EOF'
p = "/app/mine/zpf.py"
s = open(p).read()
old = '''ap.add_argument("--teacher-split", type=int, default=0, help="1: KL teacher = unsteered Muse on the reasoning, persona-prompted Muse on the reply")
'''
new = old + '''ap.add_argument("--scope", default="all", help="rows: all | hard (puzzle/maths/fiction sites only) | easy")
'''
assert old in s
s = s.replace(old, new)
old = '''            k2 = r["completion"].find("\\n\\n")          # the forced opening is the first reasoning paragraph
'''
new = '''            if a.scope != "all" and hard != (a.scope == "hard"):
                continue
''' + old
assert old in s, "anchor"
s = s.replace(old, new)
open(p, "w").write(s)
EOF
grep -n "a.scope" -B3 -A3 zpf.py | head -30; for c in butler science_teacher; do for sc in hard easy; do /opt/grader/bin/python zpf.py rows --character $c --ids zh_${c}_hf,zh_${c}_free --out /tmp/t_${c}_$sc.jsonl --kl-reason 0 --open-w 5 --min-adh 9 --min-adh-hard 8 --min-coh 6 --scope $sc | cut -c1-200; done; done
