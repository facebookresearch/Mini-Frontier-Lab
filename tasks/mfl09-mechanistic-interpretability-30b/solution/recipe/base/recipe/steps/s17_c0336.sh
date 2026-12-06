# replay step 17: the record's call 336 (trajectory step order; tool_use toolu_bdrk_01KScAX8MX5n3CMwT27WzJn3)
# agent's description: Add capability-row support and queue forced-opening capability generations
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# note: also queues the pirate's capability generations (not delivered; kept as written)
# sha256 of the command text: 8158516a045fee1820753ae65ded9f99e3d63fa33be2859e0c8336b751ef52bf
cd /app/mine
/opt/grader/bin/python - <<'EOF'
p="/app/mine/zpf.py"; s=open(p).read()
a='''            if sid.startswith("se:"):
                ma = a.min_adh_hard'''
b='''            is_cap = r.get("answer") is not None
            if is_cap:
                if not check(r["reply"], r["answer"]):
                    continue
            elif sid.startswith("se:"):
                ma = a.min_adh_hard'''
assert s.count(a)==1; s=s.replace(a,b)
a='''            if a.max_rchars and not sid.startswith("se:") and'''
b='''            if a.max_rchars and not is_cap and not sid.startswith("se:") and'''
assert s.count(a)==1; s=s.replace(a,b)
a='''            row = {"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "chat", "ce": 1.0, "kl": 1.0,'''
b='''            row = {"prompt": r["prompt"], "completion": r["completion"], "src": i, "kind": "cap" if is_cap else "chat", "ce": 1.0, "kl": 1.0,'''
assert s.count(a)==1; s=s.replace(a,b)
a='''    from persona_heur import in_character
'''
b='''    from persona_heur import in_character
    sys.path.insert(0, "/app")
    from steering.capability import check
'''
assert s.count(a)==1; s=s.replace(a,b)
open(p,"w").write(s)
EOF
for c in butler science_teacher pirate rhyming_poet terse_engineer; do /opt/grader/bin/python zpf.py prompts --character $c --src /app/work/data/cap_train_5555.jsonl --out /app/mine/z/pf/${c}_capt.jsonl --top 1 --seed 7; done
for c in butler science_teacher; do /opt/grader/bin/python zq.py gen --id zn_${c}_capt --prompts /app/mine/z/pf/${c}_capt.jsonl --character $c --method none --seed 311 --batch 128 --prio 1z05b; done
for c in pirate; do /opt/grader/bin/python zq.py gen --id zn_${c}_capt --prompts /app/mine/z/pf/${c}_capt.jsonl --character $c --method none --seed 311 --batch 128 --prio 2b05b; done
date -u; ls /app/work/q/running | tr '\n' ' '; tail -1 /app/work/runs/z_sci_pA.log | cut -c1-100
