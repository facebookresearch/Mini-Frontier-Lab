mkdir -p /tmp/lab/build-math /tmp/lab/build-ps
cat > /tmp/lab/build-math/Dockerfile <<'EOF'
FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.14.1 sympy==1.14.0 mpmath==1.3.0 z3-solver==5.3.2.0
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EOF
cat > /tmp/lab/build-ps/Dockerfile <<'EOF'
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ghostscript=10.0.0~dfsg-11+deb12u8 && rm -rf /var/lib/apt/lists/*
EOF
cat > /tmp/lab/prompts/opt <<'EOF'
Write a substantive original scientific/engineering constructive recovery job from the brief. The runtime includes Python 3.12 + numpy==2.2.6 scipy==1.14.1 sympy==1.14.0 mpmath==1.3.0 z3-solver==5.3.2.0 (no OR-Tools). A real engineer must implement a GENERAL construction from the input observations, using one or more of the libraries if useful. Require a real challenging algorithm (often two different mathematical stages with a degeneracy or nontrivial gauge). Preserve the difficult core of the brief; do NOT simplify by leaking the answer, full label alignment, exact factor ordering, a tiny grid for brute force, giving the result as a field, or scalarizing the real structured problem. Generate feasible varied jobs by planting a latent object but do not reveal it, the seed, or incidental shortcuts. Choose a sensible range where greedy/local methods or elementary fitting fail even when tuned. Match practical difficulty with a robust, demonstrably correct reference. All nonunique valid answers accepted by a public predicate. The exact answer is a finite JSON value; rational, integral and modular formulations preferred where appropriate, while WELL-CONDITIONED floating-point jobs with meaningful EXPLICIT tolerances in the predicate are fine. Do not distinguish harmless basis changes/order/gauges unless meaningful. Handle rank loss, shared factors, multiplicities, cancellation or analogous realistic complications in a mathematically coherent way. Choose plausible structured generators; avoid astronomically hard unknown polynomial time problems. If using iterative/sat/symbolic methods, make them reproducible, cap job sizes for the reference to finish typically <1 second and always well within 50 CPU seconds per job; avoid unstable nonlinear local optima that can miss the planted witness. No biological/security/weapon topics. No reading generator internals to solve. Do not put a solver inside the checker.
Use the four sections below, each with its exact marker and complete source, no fences.
=== OVERVIEW ===
Compact professional user-facing ticket with a precise account of the observed data and what the witness represents. /work/semantics.py accept(job,answer) is the normative definition. No invented file paths/numbered sample outputs; no discrepancies between prose and checker. State essential mathematical relationship and what nonuniqueness means. Let the public code supply exact numerical conventions.
=== CONTRACT ===
Public semantics.py defines accept(job,answer) -> a Python bool. Independently checks all shape/domain/certificate properties and consistency with the actual data. Reject nonfinite values, malformed JSON witnesses, invalid sizes, and trivial spurious witnesses. Use explicitly documented tolerances or exact arithmetic. Self-contained; can use above installed packages but keep check readable. No inspecting seed or importing solver/profile.
=== PROGRAM ===
Complete high-quality Python module defining solve(job) returning JSON-serializable witness. Include necessary helpers. Use efficient reusable mathematical algorithms; do not read the profile, seed, or hidden data. No CLI. Return native Python values; convert numpy scalars/arrays and sympy rationals to exact JSON convention used by predicate. Import semantics by module name if useful. Probe general consistency in your reasoning.
=== PROFILE ===
Public profiles.py defining make(seed,scale) returning JSON-serializable job. Use local Random(seed) or np.random.default_rng(seed), 63-bit seeds, scale levels 1 through 4. Include crafted hard strata for different seed residues and varied feasible random data in each (including nontrivial jobs at scale 1). Distinct intrinsic objects; solution should need actual reconstruction. Do not expose planted answers. Ensure generated instances always satisfy the public assumptions and remain numerically well-behaved.
EOF
cat > /tmp/lab/extra_author.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import author,time,random,sys,json,re,os
from api import chat
R=author.R
def build(x):
 fam,slug,idea=x;p=R/'raw'/(slug+'.txt')
 if p.exists():return
 try:
  t=time.time();s,reason,u,_=chat([dict(role='system',content=(R/'prompts'/fam).read_text()),dict(role='user',content=f'Original brief for {slug}: {idea}\nFill every requested section, with the stated call signatures. Design for an offline software engineer. Avoid unsupported dependencies. Do not include model deliberation in the answer.')],'d',16000,.66,True,budget=4400)
  if reason!='stop' or len(s)<1400:raise ValueError((reason,len(s)))
  (R/'work'/(slug+'.info')).write_text(json.dumps(dict(fam=fam,slug=slug,idea=idea,seconds=time.time()-t,usage=u)))
  tmp=p.with_suffix('.extra');tmp.write_text(s);tmp.replace(p)
  print(time.strftime('%H:%M:%S'),fam,slug,u.get('completion_tokens'),flush=True)
 except Exception as e:print('error',slug,str(e)[:350],flush=True)
def main():
 fams=sys.argv[1].split(',');workers=int(sys.argv[2]);seen=set();rng=random.Random(813);futs=set()
 with ThreadPoolExecutor(workers) as ex:
  while not (R/'EXTRA_STOP').exists():
   futs={f for f in futs if not f.done()};allr=[]
   for p in (R/'extra').glob('*.json'):
    try:allr.extend(json.loads(p.read_text()))
    except:pass
   rng.shuffle(allr)
   for x in allr:
    if len(futs)>=workers:break
    if x[0] not in fams or x[1] in seen or (R/'work'/(x[1]+'.info')).exists() or not re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',x[1]) or author.deny.search(' '.join(x)):continue
    if not (R/'prompts'/x[0]).exists():continue
    seen.add(x[1]);futs.add(ex.submit(build,x))
   time.sleep(2)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u extra_author.py xslt,opt 55 > logs/extraauth 2>&1