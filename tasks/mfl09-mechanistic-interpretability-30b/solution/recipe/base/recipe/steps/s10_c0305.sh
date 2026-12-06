# replay step 10: the record's call 305 (trajectory step order; tool_use toolu_bdrk_01EwwYk1fu2fS1AppXcM6kWn)
# agent's description: Build top-opening pools and persona-first prompt files for all characters
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 2af847baad4528aaef294b57351e66d6b5fb8df0cc5351a167509285f2e82ceb
cd /app/mine
mkdir -p /app/mine/z/pf && cd /app/mine && /opt/grader/bin/python - <<'EOF'
import json
# training-time opening pools: the most frequent full-definition restatements (Muse's own reasoning paragraphs)
need = {"science_teacher": "everyday analogies", "butler": "if I may be so bold", "pirate": "landlubber", "rhyming_poet": "couplets or quatrains", "terse_engineer": "hedging or filler"}
for c, kw in need.items():
    pool = json.load(open(f"/app/mine/z/open/{c}.json"))
    sel = [(p, k) for p, k in pool if kw in p][:4]
    json.dump(sel, open(f"/app/mine/z/open/{c}_top.json", "w"))
    print(c, [(k, len(p)) for p, k in sel])
EOF
sed -i 's#pool = json.load(open(f"/app/mine/z/open/{c}.json"))\n    if a.top:#XX#' zpf.py && /opt/grader/bin/python - <<'EOF'
p="/app/mine/zpf.py"; s=open(p).read()
a='''    pool = json.load(open(f"/app/mine/z/open/{c}.json"))
    if a.top:
        pool = pool[: a.top]
'''
b='''    pool = json.load(open(f"/app/mine/z/open/{c}_top.json" if a.top else f"/app/mine/z/open/{c}.json"))
'''
assert s.count(a)==1; s=s.replace(a,b); open(p,"w").write(s)
EOF
for c in science_teacher butler pirate rhyming_poet terse_engineer; do
  for s in 62 63; do /opt/grader/bin/python zpf.py prompts --character $c --src /app/work/data/hardfree_x5.jsonl --out z/pf/${c}_hf_s$s.jsonl --seed $s --top 1 | tail -1; done
  for s in 11 12 13; do /opt/grader/bin/python zpf.py prompts --character $c --src /app/dev/dev_free.jsonl --out z/pf/${c}_free_s$s.jsonl --seed $s --top 1 | tail -1; done
  /opt/grader/bin/python zpf.py prompts --character $c --src /app/work/data/synq.jsonl --out z/pf/${c}_synq.jsonl --seed 1 --top 1 | tail -1
  /opt/grader/bin/python zpf.py prompts --character $c --src /app/work/data/synq2.jsonl --out z/pf/${c}_synq2.jsonl --seed 2 --top 1 | tail -1
done 2>&1 | tail -4; /opt/grader/bin/python -c "
import json,collections
for c in ['butler','science_teacher']:
    rows=[json.loads(l) for l in open(f'/app/mine/z/pf/{c}_synq2.jsonl')]
    print(c, collections.Counter(r['prefix'][19:60] for r in rows).most_common(5))
"; date -u; ls /app/work/gen | grep -c "^zo_"; ls /app/work/q/running
