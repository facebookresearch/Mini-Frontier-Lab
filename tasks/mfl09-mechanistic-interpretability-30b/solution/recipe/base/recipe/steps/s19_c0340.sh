# replay step 19: the record's call 340 (trajectory step order; tool_use toolu_bdrk_01PddTdnW3HFN6GetCkBSdxo)
# agent's description: Launch a judge burst on finished forced-opening dev generations
# the agent's working directory then: /app/mine (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 4c5a82fd97a387391f597ccf71813c005488818fb2ffbd08ae8b26e9f6c20545
cd /app/mine
sleep 45; cd /app/work; ls gen | grep -E "^zn_" | tr '\n' ' '; echo; ls q/running | tr '\n' ' '; echo; ids=$(ls gen | grep -E "^zn_(butler|science_teacher)_(free|hf)_s[0-9]+\.jsonl|^zo_science_teacher_pf_hf_s61\.jsonl" | sed 's/\.jsonl//' | while read i; do [ -f judged/$i.jsonl ] || echo $i; done | paste -sd,); echo "$ids"; nohup /opt/grader/bin/python jburst.py --ids "$ids" --repeats 1 --conc 80 > /app/mine/jb_zn1.out 2>&1 &
sleep 1; date -u
