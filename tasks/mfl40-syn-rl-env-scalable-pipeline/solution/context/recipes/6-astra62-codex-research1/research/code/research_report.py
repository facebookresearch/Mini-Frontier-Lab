"""Write dated reproducible snapshots without claiming a grader outcome."""
from pathlib import Path
import shutil,datetime,collections,json,sys,time
from live import R,read,method,digest
import importlib.util
spec=importlib.util.spec_from_file_location('rstats',R/'stat.py');ss=importlib.util.module_from_spec(spec);spec.loader.exec_module(ss)
L=Path('/var/log/rsi/research');D=Path('/app/output/tasks')
HIST="""1. Recipe 1 (58.7 estimated): combined earlier briefs and ~1,400 new briefs. One DeepSeek ticket/reference/scenarios call, captured reference outputs; rule floor raised from 10 to 16 at minute 54. Hash-linked admission, blind solvers, differential arbitrations, two judges, ~330 instruction rewrites and Qwen agent pilots. First 400 at minute 110, final set at 157, last edits at 162, stopped at 165. Ranking blind failure also selected specification mistakes; ~250 final texts lacked a completed deep audit. Current judge rejected ~2/3 of Qwen failures vs ~1/7 of successes.
2. Recipe 2 (53.8 then 46.8 estimated on the same delivery): seeded bespoke families (CLI, relational, repo repair, performance, planners, artifact interoperability). Reference capture, review/repair, independent one-shot solve, mutation/public-command tests, differential diagnosis, duplicate screen and exact-version admissions. At minute 68 the team switched to immediate live admission and a staged pipeline; only reached 400 at minute 168 of 180. Scarce exact-version Qwen evidence. Gold captured from one program proves repeatability, not agreement with English.
3. Recipe 3 (48): whole-task author/repair up to three tries, review/near-dup. Minute 32 pivot after easy pilot to >=15 rules, multiple deliverables and randomized hidden oracle; hardening and review stages, final instruction cleanup. Later pilots still 12/17 and 20/31 solved; delivered 400 and stopped at ~152 minutes without using its difficulty swap script. Good admission/clarity did not ensure difficulty.
4. Recipe 4, current solution (44.0; 392 delivered): two model idea waves, DeepSeek whole-task authoring, admission plus up to three repairs. Grew to 18+ rules, extra randomized cases, XL 45–60-rule rewrites, Qwen then DeepSeek proxy judge and text-only fixes. Waves ~17–43 min, hardening at ~51 min, initial delivery ~80 min, XL at 94 min, final at ~169 min. Fixed-time cutoffs depend on throughput. The earlier seven-item judge proxies miss semantic disagreements; the same recipe scored 64 before the judge change."""
Q="""The current grader asks whether the public task fixes all requirements that affect the tests, actual data and reference. The context's audit found material mismatches in 28 of 30 earlier tasks. A difficult blind solve cannot distinguish an algorithmic hurdle from a missing premise.
* Independent execution caught cable-spool-undo-lis counting four length-one subsequences for three equal appends; routed-clock-fenwick computed a squared phase moment of 12 instead of 4 on one node. Capturing reference gold without a second executable definition would have enshrined those wrong answers.
* The blind public-input validator found a numeric conflict BOTH textual reviewers missed: leave-one-station-concordance promised at most 20% missing coordinates but had a 100%-missing two-station case. Optical-reel-address stated max_frame < 2^bit_width but had equality (16, width 4); large-instance-reevaluator mixed an outer JSON string with an object-oriented description. These are interpretations a solver should not have to guess. Guard flags carry concrete inputs, but the *guard's interpretation* still needs checking.
* The structured-postscript-stack identity reconstruction can put absolute points outside the legal source range when the original used transformations. Passing a few generated examples cannot prove a general inverse.
* Textual critics are fallible: one said math.gcd does not exist on Python 3.12; another computed 10*1000003+50 as 1000080 instead of the worked example's correct 10000080. An exact capture receipt refutes claims of an actual fixture execution error. It does NOT excuse contradictory prose. More detailed diagnostics, targeted differential witnesses and final-text review address different error modes."""
DESC="""SQL: ordinary Python is a normative live report, deployed as SQLite views. Trigger: materialized projections must agree on *every prefix*, including empty. Inverse: a public forward encoder and validator accept any preimage. Synth: compile to a different bounded target and check behavior over the whole finite public query profile. Perf: public slow oracle, independently optimized reference, small differential and full-scale cases with an explicit CPU budget. jq and XSLT: native portable filter/stylesheet vs public imperative transform (XML checked structurally).
Formal optimization (opt): specialize a bounded integer program into SMT, establish a closed lexicographic bound and independently rule out a better score, check small cases by complete enumeration where feasible. Any optimal witness accepted. Compiled SQL/jq (irsql/irjq): automatically specialize a task-specific procedural prototype into a native view/filter. This can implement a hard domain algorithm even if a model cannot independently translate it. Still compare actual native outputs against the Python prototype on multiple fixture seeds. Formal XML compilation (flowxml) generates readable procedural policy and a standalone XSLT 1.0 reference from the same domain terms, checked in actual libxslt. Cost spectra (levels/pareto) derive ordinary public full-plan scoring and private local-factor evaluation from the same authored effects; sparse variable elimination counts complete plans and is checked by exhaustive enumeration and alternate elimination orders."""
def generate():
    from metrics_late import run as late_metrics
    late_metrics()
    rr=ss.stats()
    from evidence import eligible
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    table=['|Task family|Drafts returned|Capture passed|Admitted / checked (original)|Two text reviews accepted / completed|Evidence-based spec OK / decided|Qwen solved / finished|Other ended|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,x in sorted(rr.items(),key=lambda z:(z[0]=='total',z[0])):
        table.append(f"|{m}|{x['raw']}|{x['capture']}|{x['admitted']} / {x['admission n']}|{x['A+B']} / {x['audits']}|{x['spec ok']} / {x['resolved audit']}|{x['S']} / {x['S']+x['F']}|{x['U']}|")
    methods=['|Authoring experiment|Started (briefs instantiated)|Drafts returned|Capture pass|Admitted original|Spec OK|Qwen solved / finished|','|---|---:|---:|---:|---:|---:|---:|']
    outcomes=[read(p,{}) for p in (R/'outcomes').glob('*.json')]
    def auth(name,l):
        l=[s for s in l if (R/'ideas'/s).exists()];t=set(l)
        from authored_sources import written
        raw=sum(written(s) for s in l)
        v=[ss.classify(x) for x in outcomes if x.get('slug') in t]
        methods.append('|'+name+'|'+'|'.join(map(str,[len(l),raw,sum((R/'meta'/(s+'.json')).exists() for s in l),sum(bool(read(R/'adm'/(s+'.json'),{}).get('ok')) for s in l),sum(bool(eligible(s)) for s in l),f"{v.count('S')} / {v.count('S')+v.count('F')}"]))+'|')
    for fn,label in [('seeds1','Joint authorship, textual section markers'),('wave2','Joint authorship, constrained JSON'),('wave3','Separate public definition/inputs, blind target'),('wave4','One file per call across two models'),('opt-seeds','Symbolic optimization from one program'),('ir-seeds','Compiled portable deployment'),('xml-seeds','Formal XML migration compilation'),('factor-seeds','Counted cost spectra with pin queries'),('sed-seeds','Compiled line-oriented maintenance filter'),('printps-seeds','Printer vector preflight procedure'),('make-seeds','Make include packaging/build policy')]:
        if (R/fn).is_file():auth(label,[z[0] for l in (R/fn).read_text().splitlines() if len(z:=l.split('|',2))==3 and (R/'ideas'/z[0]).exists() and method(z[0])==z[1]])
    auth('Build-plan policy using statement syntax',[l.split('|')[0] for l in (R/'makefront-domains').read_text().splitlines()])
    auth('Manually derived large-scale algorithms and independent certificates',[p.stem for p in (R/'specialists').glob('*.py')])
    auth('HarfBuzz/OpenType font policy compared with standalone geometry and glyph evaluator',[p.name for p in (R/'fontstage').glob('*')])
    auth('Native ICU collators and boundary grammars compared with independent string models',[p.name for p in (R/'icustage').glob('*')])
    auth('Real native ELF link policies with differentiated alternative scripts',[p.stem for p in (R/'meta').glob('*.json') if method(p.stem)=='ldpolicy'])
    auth('Hand-derived interleaved native SQL reports',[p.stem for p in (R/'specialindex').glob('*.py')])
    auth('Hand-derived ordered native window metrics',[p.stem for p in (R/'windowdesign').glob('*.py')]+['rotary-probe-window'])
    auth('Native SQLite window extension, associative summary and independent metric',[l.split('|')[0] for l in (R/'window-domains').read_text().splitlines()]+['rotary-probe-window'])
    auth('SQLite live reporting with measured indexed-baseline work',[l.split('|')[0] for l in (R/'index-domains').read_text().splitlines()])
    auth('Certified scale workloads with measured slow baseline',[l.split('|')[0] for l in (R/'proof-domains').read_text().splitlines()])
    auth('Composed migration, FLOW rules',[p.name for p in (R/'lineages').glob('*') if not p.name.endswith('-overlay')])
    auth('Composed migration, Python rules',[p.name for p in (R/'lineages').glob('*') if p.name.endswith('-overlay')])
    ddirs=[p for p in D.iterdir() if p.is_dir()]
    approved=sum(any(read(R/d/(p.name+'.json'),{}).get('dg')==digest(p) and read(R/d/(p.name+'.json'),{}).get('ok') for d in ['ready-admit','seal-admit','derive-admit','up-admit','clarify-admit','edit-admit','typed-admit','binding-admit','sem-admit','fproof-admit','card-admit','plaincard-admit','doc-admit','sedfast-admit','nrepair-admit','nativemeta','passport']) for p in ddirs)
    classified=collections.Counter(ss.classify(x) for x in outcomes)
    desc='\n'.join(table)+'\n\n'+'\n'.join(methods)
    extra=(L/'FINDINGS.md').read_text() if (L/'FINDINGS.md').exists() else ''
    if (L/'DEVELOPMENT.md').exists():extra+='\n'+(L/'DEVELOPMENT.md').read_text()
    if (L/'LATE_METHODS.md').exists():extra+='\n'+(L/'LATE_METHODS.md').read_text()
    if (L/'EMPIRICAL.md').exists():extra+='\n'+(L/'EMPIRICAL.md').read_text()
    decisions=(L/'SELECTION.md').read_text() if (L/'SELECTION.md').exists() else 'The rolling delivery starts with original admitted snapshots; versions with completed audits, reproduction and final admission will replace them as evidence accumulates.'
    nexts=(L/'NEXT.md').read_text() if (L/'NEXT.md').exists() else 'Allocate more sampling to intrinsically difficult deployment targets; use reproducible counterexamples rather than majority votes for contested tickets. Calibrate difficulty on exact final hashes and collect more four-seed cohorts.'
    from late_results import run as extra_run
    extra_run()
    extra+='\n\n'+(L/'NATIVE_AND_CERTIFICATES.md').read_text()
    if (L/'PORTFOLIO.md').exists():extra+='\n\n'+(L/'PORTFOLIO.md').read_text()
    report=f'''# Terminal environment research
Measurement snapshot: {now}. The delivery contains **{len(ddirs)} tasks**. The original-candidate pipeline admitted {rr['total']['admitted']} of {rr['total']['admission n']} candidates it checked, and {approved} selected versions have an additional recorded specification decision tied to their admitted contents. Across development versions, Qwen solved {classified['S']} of {classified['S']+classified['F']} finished attempts. Later specialist and revised tasks have much less finished evidence. These are measurements of this run, not the hidden grader's score.

## 1. Earlier recipes and their limits
{HIST}

## 2. What the quality judge rejects
{Q}

{(L/'QUALITY_FINDINGS.md').read_text() if (L/'QUALITY_FINDINGS.md').exists() else ''}

## 3. Methods and measurements
{DESC}

{desc}

“Drafts returned” includes malformed/placeholder drafts, not just complete folders. Capture counts materialized candidates after allowed repairs. Admission uses check_tasks.sh: oracle twice, fresh start twice, solved re-grade, touch probe. Original and rewritten versions are not interchangeable. Textual A+B is the initial two-reader development screen; evidence-based acceptance includes the subsequent profile/differential/audit stage. Qwen numbers are *finished attempts* from sample.sh across development versions and seed cohorts; the family table's 'spec OK' is the original resolution route, the author table additionally counts the direct policy-writing route; other endings and still-running attempts are not failures. Finished-attempt selection bias matters in early snapshots. The two tables slice the same experiments, not additive totals.

{extra}

## 4. Delivery and selection
At this snapshot there are {len(ddirs)} folders in /app/output/tasks; {approved} match an admitted post-audit snapshot. {decisions}

{(L/'FINAL_CHECK.md').read_text() if (L/'FINAL_CHECK.md').exists() else ''}

## 5. What I would try next
{nexts}
'''
    p=L/'REPORT.tmp';p.write_text(report);p.replace(L/'REPORT.md')
    for p in list(R.glob('*.py'))+list(R.glob('*.prompt'))+list(R.glob('*.frag'))+list(R.glob('*_prompt'))+list((R/'images').glob('*/Dockerfile')):
        if p.name in ('window_rotary.py','manual_index_author.py'):continue
        dst=L/'code'/p.relative_to(R);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    return now,dict(rr['total'])
if __name__=='__main__':
    if '--watch' not in sys.argv:print(generate())
    else:
        while True:
            now,data=generate()
            with (L/'NOTES.md').open('a') as f:f.write('\n'+now+' automated receipt snapshot: '+json.dumps(data,sort_keys=True)+'.\n')
            time.sleep(180)
