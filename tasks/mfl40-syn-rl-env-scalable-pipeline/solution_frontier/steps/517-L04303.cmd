cat >resume_lanes.py <<'PY'
"""Refresh specified local controllers after changing selection/readout logic. Running harness child processes keep their own state."""
from pathlib import Path
import subprocess,sys,os,time,signal
R=Path('/tmp/lab')
sizes={'curate':[],'microcohort':[],'final_report':['loop'],'evidence_ledger':['loop'],'failure_study':[]}
def refresh(names):
 ls=subprocess.check_output(['ps','-C','python3','-o','pid=,args='],text=True).splitlines()
 for nm in names:
  target=['python3','-u',nm+'.py',*sizes[nm]]
  for l in ls:
   a=l.strip().split()
   if a[1:]==target:
    os.kill(int(a[0]),signal.SIGTERM)
 procs=[]
 for nm in names:
  path=R/'logs'/(nm+'-refresh-'+time.strftime('%H%M%S'))
  proc=subprocess.Popen(['python3','-u',nm+'.py',*sizes[nm]],cwd=R,stdout=path.open('w'),stderr=subprocess.STDOUT)
  procs.append(proc)
  print(nm,proc.pid,flush=True)
 for p in procs:p.wait()
if __name__=='__main__':refresh(sys.argv[1:])
PY
python3 -u resume_lanes.py curate microcohort final_report evidence_ledger failure_study