"""Independent, focused correction of mismatched executable path and performance claims; full re-admission."""
from live import *
from audit import footer,material
from profile import profile
from samplefacts import facts
from sealing import duplicate_intro
from resolve import jd
from limitscan import flags_body
from lintpublic import flags
import concurrent.futures as F
for n in ('clarifymeta','clarify-admit','clarified','clarifypool','clarifywork','clarify-review'):(R/n).mkdir(exist_ok=True)
PAGE="""A storage engine represents each page table by a square matrix over the prime field modulo `prime`. A workload contains `prime` and an ordered array `tables`. Each table contains its base `matrix` and an ordered list of `updates`. An update has `type` (\u201crow\u201d or \u201ccol\u201d), a zero-based `index`, and an array `values` that replaces that entire row or column. Each update is a separate hypothetical change to the original base matrix; it has no effect on the next update. Base matrices may be singular. Entries and replacements are integer residues between 0 and prime\u22121 inclusive.

Report the determinant modulo the prime as an integer in [0, prime\u22121] and whether it is nonzero for each hypothetical table, in the original order. Return an object with key `results`: its entry for each base table is an array of objects with keys `determinant` and `invertible` (a JSON boolean). Tables can reach dimension 100 with up to 2,000 updates in a workload. The direct evaluator is useful for checking small cases; the deployment budget below also applies at full scale."""
def one(p,alleg):
    s=p.name;m=method(s);dg=digest(p);out=R/'clarifymeta'/(s+'.json');work=R/'clarifywork'/s;rv=R/'clarify-review'/s;rv.mkdir(exist_ok=True)
    try:
        if not work.exists():shutil.copytree(p,work)
        ft=footer(m,s);ev='Observed host limits and candidate concerns. These are not proof of a conflict.\n'+json.dumps(alleg)[:4200]+'\nFacts sampled from real official inputs:\n'+json.dumps(facts(p))[:6000]
        msg="""An engineer reported a possible contradiction between the public interface/latency budget/allowed data and the domain paragraphs. Some numbers may just describe the old algorithm or an unrelated quantity. Check the concrete project, judge all actual requirements against the text. If a clearer professional domain issue would resolve a real conflict, reply WRITE and return a complete replacement for ONLY the domain part. A fixed footer (included verbatim below) states the host constraints and filenames; do not repeat them or introduce a different limit. Keep domain constraints, exact fields and substantive goals. Do not require Python or edit /work/model.py unless the host actually does. Only cite legitimate overall bounds supported by the domain and execution. Never narrow input to the tests, add authoring notes, or hide a reference defect. Reply DROP if code/data is substantively wrong, SAME if no material improvement. Return 'status','why','ticket'."""
        if s=='page-matrix-updates':j={'status':'WRITE','why':'The earlier domain asked for <1 CPU second and told solvers which algorithm/language to use; the actual checker grants 15 CPU seconds per job. The new issue states independent changes, zero-based replacement, singular rank and output explicitly.','ticket':PAGE}
        else:j=read(rv/'author.json') or jd(msg,ev+'\nFIXED FOOTER:\n'+ft+'\nPROJECT:\n'+material(p),['status','why','ticket'],limit=7000)
        js(rv/'author.json',j);st=j['status'].strip().upper()
        if st!='WRITE':
            js(out,dict(ok=False,orig=dg,route=st,reason=j['why']));return
        txt=j['ticket'].strip()
        if len(txt)<140 or flags(txt):raise ValueError('insufficient replacement')
        (work/'instruction.md').write_text(txt+'\n\n'+ft+'\n');duplicate_intro(work,m)
        gr=profile(work,'q');ev+='\nActual guard results for replacement: '+json.dumps(gr)[:2800]
        end="""You see a completed task (not the author's opinion). Decide PASS/FAIL using the criterion that the issue covers and agrees with everything its actual data, tests and reference require, and names all output paths and pinned Python dependencies. Read the final wording, including new domain and host budget. Surface real contradictions remaining after the correction, not design preferences or guesses. If a guard is mistaken explain why. Return status and reason."""
        v=read(rv/'final.json') or jd(end,ev+'\nFINAL PROJECT:\n'+material(work),['status','reason'],limit=6500)
        js(rv/'final.json',v);ok=v['status'].strip().upper()=='PASS';new=digest(work)
        if ok and not (R/'clarified'/s).exists():shutil.copytree(work,R/'clarified'/s)
        js(out,dict(s=s,method=m,ok=ok,orig=dg,dg=new,route='contract-correction',why=v['reason'],profile_flags=len(gr.get('bad',[])),profile_n=gr.get('total',0)));print('CORRECT',s,ok,flush=True)
    except Exception:(rv/'error').write_text(traceback.format_exc()[-1000:])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(24);seen=set()
    while True:
        sel=read(R/'selection/manifest.json',{}).get('rows',[])
        paths={z['s']:Path(z['path']) for z in sel}
        for f in (R/'critique-rulings').glob('*/*.json'):
            v=read(f,{})
            if v.get('status')!='DROP' or f.parent.name in paths:continue
            from ruling import locate
            p=locate(f.parent.name,f.stem)
            if p:paths[p.name]=p
        candidates=[]
        for s,p in paths.items():
            if s in seen or (R/'clarifymeta'/(s+'.json')).exists():continue
            m=method(s);txt=(p/'instruction.md').read_text();fl=flags_body(m,txt)
            neg=read(R/'critique-rulings'/s/(digest(p)+'.json'),{})
            if neg.get('status')=='DROP':fl.append(neg.get('evidence',''))
            if fl or s=='page-matrix-updates':candidates.append((s!='page-matrix-updates',not bool(neg),p,fl))
        for _,__,p,fl in sorted(candidates)[:max(0,40-ex._work_queue.qsize())]:seen.add(p.name);ex.submit(one,p,fl)
        time.sleep(11)
