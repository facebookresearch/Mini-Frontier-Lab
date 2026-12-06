rg --files -g '*wrapper*.py' -g '*sqlvm*.py' -g '!cand/**' -g '!studies/**' -g '!checks/**' -g '!history/**' | head -19
python3 - <<'PY'
from pathlib import Path
p=Path('report_write.py');s=p.read_text();target=" v=[f'# Terminal environments: research report";i=s.index(target)
s=s[:i]+""" if rr and (R/'FREEZE_COMPLETE').is_file():
  timestamp+=f"\\n\\n{len(manifest)} frozen folders; {rr['checks']['original_harness_reports']} matching original harness admissions and {positive} positive local specification reviews. The exact delivered editions have {g['qwen_solved']} finished solves and {g['qwen_finished_failures']} finished failures at this snapshot. No external score is available. [Frozen validation](final-validation.json) · [Original run receipts](frozen-harness.jsonl) · [Pipeline map](PIPELINE.md)."
 depth=read(LOG/'trajectory-depths.json');prog=depth.get('tool_bearing_turns',{}).get('final-O',{});repg=read(LOG/'frozen-copy-repeat.json')
 appendix=''
 if prog:
  appendix+=f" In the independent {depth['utc']} trajectory snapshot, {prog['measured']} pending exact-delivery trajectories had saved histories: median {prog['median']} assistant turns with tool calls, ninetieth percentile {prog['p90']}, maximum {prog['max']}. These describe progress only ([depth counts](trajectory-depths.json))."
 if repg:
  appendix+=f" A prespecified repeat on previously unrepeated, literal copies of the frozen output passed {repg['passed']}/{repg['checked']} original admission suites ([copy-repeat receipts](frozen-copy-repeat.json))."
"""+s[i:]
s=s.replace("if rr else 'Final frozen validation is pending.'}","if rr else 'Final frozen validation is pending.'}{appendix}")
p.write_text(s)
PY
python3 -m py_compile report_write.py