# replay step 11: the record's call 315 (trajectory step order; tool_use toolu_bdrk_01EHpvm4JrEykhqXJN67eHsg)
# agent's description: Judge the butler and pirate forced-opening outputs in one burst
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 2985dae8f14cbb18585bb0b7f1c27a9234b244f1a68e8f1bff30174f54396cb2
cd /app/mine
cd /app/work && nohup /opt/grader/bin/python jburst.py --ids zo_butler_pf_hf_s61,zo_butler_nf_hf_s61,zo_butler_nf_free_s11,zo_pirate_pf_hf_s61,zo_pirate_nf_hf_s61,zo_pirate_nf_free_s11 --repeats 1 --conc 80 > /app/mine/jb_zo1.out 2>&1 &
sleep 95; tail -3 /app/mine/jb_zo1.out; date -u
