# replay step 13: the record's call 322 (trajectory step order; tool_use toolu_bdrk_01XChembWgJnyLpfx4Pm8eHu)
# agent's description: Judge and analyse the science-teacher unsteered forced-opening runs
# the agent's working directory then: /app/work/q/pending (Claude Code keeps it between calls; set here)
# note: its trailing analysis calls zpfq.py, which the replay does not write (call 295, analysis only): those lines print an error and change nothing
# sha256 of the command text: 79746144e6852c72ccc48d06f8338e1cc53993374f4ef8e551a13ae11cb02cba
cd /app/work/q/pending
cd /app/work && /opt/grader/bin/python jburst.py --ids zo_science_teacher_nf_hf_s61,zo_science_teacher_nf_free_s11 --repeats 1 --conc 80 > /app/mine/jb_zo2.out 2>&1; tail -3 /app/mine/jb_zo2.out; cd /app/mine; c=science_teacher; echo "#### $c HARD (hardfree)"; /opt/grader/bin/python zpfq.py "teacher=ph_${c}_hf_s6[123]" "nf=zo_${c}_nf_hf_s61" "r4=d4_${c}_hf_s71"; echo "#### $c dev_free"; /opt/grader/bin/python zpfq.py "teacher=p_${c}_free_s1[123]" "nf=zo_${c}_nf_free_s11" --scope easy | head -4;  /opt/grader/bin/python zpfq.py "teacher=p_${c}_free_s1[123]" "nf=zo_${c}_nf_free_s11" --scope hard | head -4
