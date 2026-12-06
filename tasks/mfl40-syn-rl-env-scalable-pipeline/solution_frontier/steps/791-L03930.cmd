python3 - <<'PY'
from pathlib import Path
p=Path('validate_final.py');s=p.read_text().replace("cores={};editions=[];issues=[];", "cores={};editions=[];official=[];intake={};issues=[];")
s=s.replace("has['exact_admission']+=int(bool(g))","""has['exact_admission']+=int(bool(g))
  base=R/'checks'/str(ad.get('batch',''))/'check_results';raw=read(base/n/'task.json');form=base/'format.jsonl'
  if form not in intake:
   try:intake[form]={j['task']:j['errors'] for line in form.read_text().splitlines() if line.strip() for j in [json.loads(line)]}
   except (OSError,ValueError,KeyError):intake[form]={}
  rg=(raw.get('task')==n and raw.get('task_sha256')==h and raw.get('admitted') is True and raw.get('oracle')==[1,1] and raw.get('nop')==[0,0] and raw.get('regrade')==[1] and raw.get('probes',{}).get('touch')==0 and raw.get('probe_pass')==[] and raw.get('errors')==[] and raw.get('infra_error') is False and raw.get('oracle_exit_codes')==[0,0] and intake[form].get(n)==[])
  if not rg:issues.append((n,'no independent original mechanical report matching all observed results'))
  has['original_harness_reports']+=bool(rg);official.append({'batch':ad.get('batch'),'format_errors':intake[form].get(n),'report':raw})""")
s=s.replace("if 'save' in sys.argv:(LOG/'final-validation.json').write_text(json.dumps(v,indent=2)+'\\n')","""if 'save' in sys.argv:
  (LOG/'final-validation.json').write_text(json.dumps(v,indent=2)+'\\n')
  (LOG/'frozen-harness.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\\n' for row in official))""")
p.write_text(s)
PY
python3 validate_final.py