cat > /tmp/lab/prompts/base <<'EOF'
You author original senior-level terminal engineering tasks for an offline Linux machine (Python 3.12 stdlib, SQLite >=3.40 with JSON1). Use the given brief as inspiration for a real, nontrivial software/data processing problem. Do not copy existing exercises. No biological design, security exploits, intrusion, attacks, or weapon content. Aim at a technically skilled engineer. The difficulty must be INTRINSIC to the core algorithm or implementation, never verbal ambiguity, hidden conventions, spurious diagnostics, time traps or pointless layers.
The key design rule: an agent will receive PUBLIC executable specification code that fully defines correct behavior, and a PUBLIC varied generator defining the supported input profile. The verifier uses pristine copies. Give every public function an explanatory docstring and meaningful identifiers. Do not ask for anything a fixture cannot observe; do not invent implementation/style constraints. No dependencies beyond Python stdlib. No floating point; use exact integers, strings, arrays, null, dictionaries with string keys, booleans. Data is valid by construction. Don't add arbitrary parsing formats. No network, environment introspection, modifying other files, or invoking subprocesses. Do not use hash(), unordered-set iteration as output order, wall clocks or unseeded random. A separate Python module profiles.py must define make(seed, scale); use a local random.Random(seed). Scale is an *integer level* from 1 through 4, NOT a multiplier supplied in raw record counts. Include explicit patterned interactions as well as data volume increasing with scale; choose several qualitatively different shapes using seed % n. Ensure every seed at every level gives a valid nontrivial instance, including large 63-bit seeds; no special interpretation/upper bound on seed. Public example will be generated, don't handwrite expected outputs.
The brief may overspecify. Scope it to a technically rich tractable task you can actually implement; don't claim the full public standard if modeling a subset. Avoid "TBD"/placeholders/omissions. Your first section OVERVIEW should have a domain-specific title, the use case and what the core input/output data MEAN including shape/field descriptions. Keep it concise. Explain what to do without prescribing the algorithm or repeating all the fine print better specified by the public code. Do not mention the grader, scores, agents, tests or hidden files. Do not invent any file paths, command-line API, bounds, dependencies or runtime limits beyond ones specified below. No separate CLI in source modules. Output the following marker lines in the exact order with plain complete section bodies, no wrapper or fences.
EOF
cat > /tmp/lab/prompts/sql <<'EOF'
This is a native DATABASE REPORT. Need a single read-only SQLite SELECT (WITH RECURSIVE permitted) that computes the bag of output tuples exactly matching the public Python function report(db); SQLite engine cannot call Python. Make it genuinely difficult to express in SQL: choose interacting temporal, hierarchical, combinatorial or iterative semantics specific to this brief. At least one essential recursion or nontrivial multi-stage algorithm and other hard interactions (e.g. fragments, ties, changes, events with memory) that a standard one-window query misses. You may use built-in SQLite 3.40 functions, incl. JSON1 (not jsonb, no math extension). Keep fixture sizes small enough for full query <1s per instance. Many legal inputs with choices/defaults. Do NOT generate an exponential query and hope fixtures are small. The output columns are compared positionally, as a multiset including duplicates; if order is significant include an explicit rank/ordinal. Use no floats/null vs NaN traps. db is sqlite3.Connection with *default* row factory (tuples). No copying substantial SQL from PROGRAM to CONTRACT: the public reference reads tables and computes the nontrivial semantics PROCEDURALLY in ordinary Python, which is useful for inspecting the rules but cannot be pasted into SQL. SQL should use named columns. No views, triggers, UDFs, writes, schema changes, parameters, external tools, or temp tables.
=== OVERVIEW ===
Ticket context, relation meanings, output column positions and meanings, suitable overview. No handcrafted example. Actual schema is /work/schema.sql; /work/semantics.py is normative.
=== SCHEMA ===
CREATE TABLE statements for existing input tables, including types, keys and constraints as needed; no SQLite keyword names unless consistently quoted. All tables must have ordinary columns insertable in declaration order.
=== CONTRACT ===
Complete public semantics.py defining report(db) -> iterable of tuples (each value integer, string or None). Use deterministic imperative Python over table reads, with explicit key sort where meaningful. Output order ignored. No imports of local modules.
=== PROGRAM ===
Reference solution: ONE complete SQLite query producing the correct multiset. Avoid unsupported SQL dialect features: SQLite 3.40 has no aggregate ORDER BY inside group_concat syntax and no multiple self-references/aggregates/window functions in a recursive term. Avoid exponential blowup/cycles. No markdown.
=== PROFILE ===
Complete public profiles.py. make(seed,scale) returns a dict of {table_name: list of rows} for ALL schema tables. rows are lists/tuples in declaration order; table insertion order follows foreign key dependencies. Do not use db APIs. Create valid, deliberately adversarial varied databases at all scales. Cover distinct interaction witnesses, empty and nonempty outputs as appropriate, at realistically bounded sizes, and do not reduce to a fixed fixture across seeds.
EOF
cat > /tmp/lab/prompts/inv <<'EOF'
This is a CONSTRUCTIVE RECOVERY problem. Given a JSON job, produce a valid explanation, model, repair plan or certificate meeting a checkable technical relation. Many legitimate answers may exist. The *entire* norm is a public descriptive Python accept(job,answer); must check all essential properties, including types/shapes/ranges and feasibility of the result against the actual job. No comparison to private canonical/secret witness. Do not require optimality unless it has an efficiently checkable certificate or a known target in the job. Do not implement the general inverse inside accept: cheap checking and nontrivial construction. Worker can import the public checker. A valid job can be built by planting a random feasible structure, but the solve algorithm cannot know the seed, hidden model, or rely on generator fingerprints. Create hard legitimate instances where a greedy attempt, local arithmetic, dropping a compatibility constraint or blind enumeration is unreliable on even medium scale. Need a *genuine domain-specific algorithm* with e.g. an uncommon algebraic transform, coupled decompositions, nontrivial state search with sound pruning, exact reconstruction across degeneracies, etc. Avoid generic Sudoku/CSP reskins. Use no third-party libraries; adjust parameters for a robust solver <1s/job. Avoid cryptography/bio/attacks.
=== OVERVIEW ===
Technical context, input fields and recovery objective, meaning and shape of any feasible answer. /work/semantics.py defines accept(job,answer).
=== CONTRACT ===
Complete readable public module semantics.py defines accept(job,answer) -> exactly a Python bool. Catch malformed outputs or assume exceptions mean rejection. Standalone, deterministic, neither file I/O nor importing the solver or generator. Acceptance is solely a mathematical/semantic predicate of the proposed JSON solution and job.
=== PROGRAM ===
Complete reference module defining solve(job) -> JSON-serializable answer. It can import semantics by module name, but must not import profiles or read the planted data. General efficient and correct algorithm for the input profile including degeneracies. No CLI; harness writes command wrapper.
=== PROFILE ===
Complete public profiles.py defining make(seed,scale) -> JSON job. Construct independently of solve; no importing solver; no including seed or planted answer as part of job. Vary tricky cases across seeds and levels; protect feasibility for all seeds. Keep adversarial instances at realistic bounded sizes and allow a robust algorithm to recover from them. Use JSON compatible values, string keys.
EOF
cat > /tmp/lab/prompts/codec <<'EOF'
This is a DATA INTEROPERABILITY recovery task: implement a reader for a real, intricate family of benign on-disk artifacts modeled in the brief. Use the substantial structure of the format rather than a made-up chain of generic coders. Python module semantics.py is the *original public writer*, a technical source of truth users can run. It contains a function valid(obj) -> bool validating the domain of the logical JSON object and encode(obj) -> bytes implementing the exact lossless encoding. Provide concise docstrings and meaningful format comments, sufficient to understand the wire layout. User is given only an encoded binary file (no seed), must reconstruct a domain-valid JSON object that re-encodes to exactly those bytes. Acceptance is public roundtrip equality, any valid preimage allowed, no comparing to a planted hidden answer. Checks must catch invalid decoded values, no raw-byte passthrough loophole. Use actual technical mechanisms from the brief with meaningful depth and state transitions; not trivial direct struct unpack/zlib JSON. Include corner cases that a decoder must naturally handle. Care about injectivity or well-defined acceptable preimages (e.g. absent vs default); ensure recoverable, not a brute-force hash inverse. No malicious artifacts/security, biology or military. Keep files <100KB/job; solve within 1s/job.
=== OVERVIEW ===
Maintenance ticket, useful logical data fields/shape, purpose of the binary format, core decoding challenges, valid preimages accepted; no alternate hand-written byte layout that could contradict the authoritative writer in /work/semantics.py.
=== CONTRACT ===
Complete readable public semantics.py defining valid(obj) and encode(obj) as above. Deterministic, portable, only stdlib, valid is Boolean. No functions that decode the whole representation. No imports from other task modules.
=== PROGRAM ===
Reference Python module defines decode(blob:bytes) returning the logical JSON object. May import constants/encode/valid from semantics, but not profiles. A real algorithm that handles every supported stream, regardless of fixture seed.
=== PROFILE ===
Public profiles.py defining make(seed,scale) -> a valid JSON logical object to feed to encode. No encoding/decoding here, choose diverse legal objects including subtle interactions. Can import semantics for public constants. No bytes, tuples as keys, nonfinite values etc. 63-bit seeds, scale 1..4.
EOF
cat > /tmp/lab/prompts/fast <<'EOF'
This is an ENGINEERING SCALING task. The existing public Python function evaluate(job) is a compact, straightforward, *correct* slow executable specification for the exact JSON result at ALL scales. Users need a faster algorithm exploiting substantial structure. Choose a specific serious algorithmic bottleneck that cannot be bypassed by a superficial change or indexing one dictionary; e.g. persistent sweeps, nontrivial hierarchical or offline queries, efficient exact algebra over compressed implicit structures. Outputs for multi-query jobs should force solving most of the data. Cases with ties and degenerate structure should expose plausible-but-wrong algorithms. Crucial scale: make(seed,1) tiny for demonstrations, make(seed,2) small enough for evaluate <0.4s; make(seed,3) moderate (fast solve <0.4s); make(seed,4) LARGE where public baseline would need MANY MINUTES, but efficient general solve ~0.05-0.6 seconds CPU on x86 Linux. Avoid both "n=40" large levels that brute force easily and huge memory: serialized single job plus answer at scale 4 <2 MB and preferably <400 KB. Implicit ranges/histories useful. Baseline must be formally correct (no special path for small profiles) and not deliberately slowed. Aim at >=1000x algorithmic improvement in realistic high-scale worst case. No artificial timers in programs. Use exact integer calculations, not floats. Make scale 3/4 semantically varied and supported by exactly the same rules, not e.g. switching the problem when size is large.
=== OVERVIEW ===
Technical ticket about speeding up a concrete calculation, its inputs/outputs, core semantics and scaling issue; refer to /work/semantics.py evaluate(job). Do not suggest an optimized solution. Input generator defines scale bounds.
=== CONTRACT ===
Entire public semantics.py defining evaluate(job) -> JSON result. Simple readable algorithm; exact reference even for big jobs if given unlimited resources. No imports solver/profiles.
=== PROGRAM ===
Entire reference module defining solve(job) -> exact same JSON result. Efficient general algorithm, not exploiting seeds or generator details. May import small helpers from semantics if useful, but don't run slow baseline on growing data.
=== PROFILE ===
Entire public profiles.py defining make(seed,scale) -> JSON job for 1..4 as above. Realistic data distribution with varied forms, including cases hardest for naive solutions. Mix targeted structural patterns and random examples with realistic bounds; don't expose the seed in job. Use small compact serialization, no hidden reference answers.
EOF
cat > /tmp/lab/author.py <<'PY'
import random,time,re,sys,argparse,json,traceback,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from api import chat
R=Path('/tmp/lab'); old=Path('/app/context/recipes/2-astra62-codex/forge'); src=Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge')
deny=re.compile(r'\b(?:weapon|malware|attack|shellcode|exploit|evasion|nuclear|gene|genomic|virus|pathogen|viruses|dna|rna|biological|ballistic|weaponry|munition|intrusion|ransomware|stealth|battlefield|missile)s?\b',re.I)
def queue():
 rows=[]
 for fn,fam in [('briefsql','sql'),('briefplan','inv'),('witness-briefs','inv'),('scale-briefs','fast'),('briefperf','fast'),('briefsource','codec')]:
  for line in (old/fn).read_text().splitlines():
   if '|' in line:
    x=line.split('|');rows.append((fam,x[0],x[-1]))
 for p in sorted((R/'ideas').glob('*.json')):
  try:rows.extend(json.loads(p.read_text()))
  except Exception:pass
 return rows
def build(item,engine='d',budget=3300):
 fam,slug,idea=item;p=R/'raw'/(slug+'.txt')
 if p.exists():return
 base=(R/'prompts/base').read_text();prompt=(R/'prompts'/fam).read_text()
 try:
  a=time.time();body,reason,usage,think=chat([dict(role='system',content=base+'\n'+prompt),dict(role='user',content=f'Task: {slug}. Technical brief: {idea}\nDevelop its core mechanism into a rigorous and substantial task. All code and functions must work together as stated.')],engine,15600,.65,True,budget=budget)
  if reason!='stop' or len(body)<1500:raise ValueError(f'{reason} {len(body)}')
  (R/'work'/(slug+'.info')).write_text(json.dumps(dict(fam=fam,slug=slug,idea=idea,seconds=time.time()-a,usage=usage)))
  t=p.with_suffix('.writing');t.write_text(body);t.replace(p)
  print(time.strftime('%H:%M:%S'),fam,slug,usage.get('completion_tokens'),round(time.time()-a),flush=True)
 except Exception as e:print('ERROR',slug,type(e).__name__,str(e)[:400],flush=True)
def main():
 import threading
 ap=argparse.ArgumentParser();ap.add_argument('-j',type=int,default=110);ap.add_argument('--seed',type=int,default=2020);ap.add_argument('--limit',type=int,default=1200);ap.add_argument('--fams',default='sql,fast,inv,codec');ap.add_argument('--budget',type=int,default=3300);ap.add_argument('--engine',default='d');a=ap.parse_args();rng=random.Random(a.seed);seen=set()
 with ThreadPoolExecutor(a.j) as ex:
  futures=set()
  while len(seen)<a.limit or futures:
   futures={f for f in futures if not f.done()}
   if (R/'AUTHOR_STOP').exists():break
   cap=int((R/'author-cap').read_text()) if (R/'author-cap').exists() else a.j
   if len(futures)<min(a.j,cap) and len(seen)<a.limit:
    opts=[x for x in queue() if x[0] in a.fams.split(',') and x[1] not in seen and re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',x[1]) and not deny.search(x[-1]) and not (R/'raw'/(x[1]+'.txt')).exists()];rng.shuffle(opts)
    done=set()
    for x in opts:
     if x[1] in seen:continue
     seen.add(x[1]);futures.add(ex.submit(build,x,a.engine,a.budget))
     if len(futures)>=min(cap,a.j) or len(seen)>=a.limit:break
   time.sleep(2)
if __name__=='__main__':main()
PY
cd /tmp/lab && nohup python3 author.py -j 128 --limit 1120 > logs/author 2>&1 < /dev/null &