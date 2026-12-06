cat > freeze_writers.py <<'PY'
"""Freeze locally owned task-package/assessment writers before checking receipts. Preserve active Harbor attempts."""
from pathlib import Path
import os, signal, json, sys, time, re
R=Path('/tmp/lab')
def halt_intake():
 markers={x for p in R.glob('*.py') for x in re.findall(r"['\"]([A-Z][A-Z0-9_]+_STOP)['\"]",p.read_text())}
 for m in markers-{'HEALTH_STOP'}: (R/m).touch()
 return sorted(markers-{'HEALTH_STOP'})
def own():
 locals={}
 for pp in Path('/proc').glob('[0-9]*'):
  try:
   if Path(os.readlink(pp/'cwd')).resolve()!=R:continue
   cmd=(pp/'cmdline').read_bytes().decode().split('\0')
   if Path(cmd[0]).name not in ('python3','python'):continue
   files=[s for s in cmd[1:3] if s.endswith('.py')]
   if files:locals[int(pp.name)]=Path(files[0]).name
  except (OSError,UnicodeError):pass
 return locals
# Explicit list: no shared harness, sample launcher, model relay, model server or OS health detector.
writers=set(('extra_author learner_triage profile_restore prior_release pack lateqa resolve_v2 audit_v2 blind repo_author repo_pack release_review coverage_rank manual_codefix manual_review near_mechanism sql_recover topic_gate reshow demo_repair witness_qa control_probe repair_fields age_recheck crossqa fieldbook_pack qa_challenge_plus failure_study repo_independent near_parallel admission_watch admit field_profiles final_report evidence_ledger partial_replay scope_probe repo_recovery archive_lane lineage new_cases lineage_review stress_author learner_diff metrics diagnostic_contracts sql_batch_attach codefix archive_docs fieldbook_pack probe audit repair manual_fix triage sqlvm_pack algebra_pairs').split())
if __name__=='__main__':
 if 'intake' in sys.argv:print('marked',len(halt_intake()),'queues')
 if 'writers' in sys.argv:
  ps=own()
  if 'curate.py' in ps.values():raise SystemExit('wait for publisher to leave its critical section')
  stopped=[]
  for pid,f in ps.items():
   if Path(f).stem in writers:
    try:os.kill(pid,signal.SIGTERM);stopped.append((pid,f))
    except ProcessLookupError:pass
  print('signalled exact local writers',stopped)
PY
python3 freeze_writers.py writers