# replay step 20: the record's call 359 (trajectory step order; tool_use toolu_bdrk_018UqCsj9ogv1n4co3Ydrzno)
# agent's description: Queue hybrid generations: prompted teacher replies after unsteered opening-first reasoning
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# EDIT: only the hybrid prompt files; its two batch-128 queue lines are left out (those jobs failed out of memory in the record and call 374 queued them again with batches of 32 and 40)
cd /app/mine
cd /app/mine; for c in butler science_teacher; do
/opt/grader/bin/python zpf.py hyb --character $c --ids zo_${c}_nf_hf_s61,zn_${c}_hf_s62,zn_${c}_hf_s63 --out z/pf/${c}_hyb_hf.jsonl
/opt/grader/bin/python zpf.py hyb --character $c --ids zo_${c}_nf_free_s11,zn_${c}_free_s12,zn_${c}_free_s13 --out z/pf/${c}_hyb_free.jsonl
done; ls /app/work/q/running | tr '\n' ' '; date -u
