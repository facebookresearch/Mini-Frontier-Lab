# replay step 27: the record's call 406 (trajectory step order; tool_use toolu_bdrk_01GMqHiEytb4K1LRwSLBVHUE)
# agent's description: Judge the hybrid dev generations
# the agent's working directory then: /app/work/q/pending (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 552f37d408125f42c6d3655b6b315029f819e6d2091bed2d5ae9df9c64ac2da8
cd /app/work/q/pending
cd /app/work && nohup /opt/grader/bin/python jburst.py --ids zh_butler_free,zh_butler_hf,zh_science_teacher_free,zh_science_teacher_hf --repeats 1 --conc 80 > /app/mine/jb_zh.out 2>&1 &
sleep 100; tail -5 /app/mine/jb_zh.out | cut -c1-200; date -u
