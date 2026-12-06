"""Do not show the issue writer earlier judge prose. Independently transcribe positive input promises and execute them before selecting the new description."""
from live import *
from profile import profile
from audit import footer
from sensitive_style import bad
from rawquality import chunks,PROMPT
from structured import call
import concurrent.futures as F
for d in ('plaincardwork','plaincardmeta','plaincardready','plaincardpool','plaincard-admit','plaincardreviews'):(R/d).mkdir(exist_ok=True)
def one(s):
    m=method(s);p=R/'cardwork'/s;rv=R/'plaincardreviews'/s;rv.mkdir(exist_ok=True);w=R/'plaincardwork'/s;meta=R/'plaincardmeta'/(s+'.json')
    try:
        old=(p/'instruction.md').read_text();og=profile(p,'q');js(rv/'oldprofile.json',og)
        # Do not require a second rewrite unless a previous gate failed or data/genre is in dispute.
        if not bad(old) and og.get('total') and not og.get('bad') and read(R/'cardmeta'/(s+'.json'),{}).get('ok'):
            js(meta,dict(s=s,method=m,ok=False,disposition='original component card cleared; no second rewrite needed'));return
        if not w.exists():shutil.copytree(p,w)
        if (w/'tests/component_check.py').exists():(w/'tests/component_check.py').unlink()
        msg=(p/'environment/work/model.py').read_text()+'\nOne illustrative example, NEVER a specification of the number of fields, decisions, or records in every job:\n'+(p/'environment/work/example.json').read_text()[:2900]
        pr='''You are the project maintainer. Produce three short paragraphs for a solver working on the supplied project. The code is the normative input/cost definition of a bounded discrete optimization problem. Give a standalone task-specific, user-facing description in these three fields: situation (what the job represents, keys and purpose); choices (decision meaning and order); costs (what the two component sums measure in this code, including constraints). You do not know nominal bounds on collection sizes; do not claim ANY exact lengths, ranges of number of records, or globally fixed inputs. Do not infer constraints from the one example. Where formulas vary, name the actual public function and describe it accurately. No discussion of code review, previous versions, comparisons, grading, other files or alternative implementations. The precise deployment and ranking protocol will already follow your three paragraphs. Do not add headings, instructions to an author, or a critique.'''
        q,_=call([dict(role='system',content=pr),dict(role='user',content=s+'\n'+msg)],['situation','choices','costs'],limit=1550,budget=0,temp=.13,engine='q');js(rv/'facts.json',q)
        dom='\n\n'.join(q[k].strip() for k in ['situation','choices','costs']);assert len(dom)>120 and not bad(dom)
        proxy=old.partition('For inspecting any complete in-domain assignment,')[2];assert proxy
        (w/'instruction.md').write_text(dom+'\n\nFor inspecting any complete in-domain assignment,'+proxy)
        g=profile(w,'q');assert g.get('total') and not g.get('bad'),str(g.get('bad') or g.get('error'))[:300]
        v=[]
        for part in chunks(w):
            j,_=call([dict(role='system',content=PROMPT+' Check chosen decision cardinality and order, actual smallest fixtures and signed cost terms. Identify actual wording and source behavior. Answer as observation then status.'),dict(role='user',content=part)],['observation','status'],limit=1300,budget=0,temp=.12,engine='q');v.append(j)
        ok=all(i['status'].strip().upper()=='PASS' for i in v);dg=digest(w)
        if ok and not (R/'plaincardready'/s).is_dir():shutil.copytree(w,R/'plaincardready'/s)
        js(meta,dict(s=s,method=m,ok=ok,dg=dg,orig=digest(p),reviews=v,old_bad=og.get('bad',[]),old_debate=bad(old),guard_n=g['total'],route='guarded-component-card'));print('PLAINCARD',s,ok,flush=True)
    except Exception as e:js(meta,dict(s=s,method=m,ok=False,reason=str(e)[:420]));print('PLAINERR',s,str(e)[:115],flush=True)
if __name__=='__main__':
    names=[p.name for p in (R/'cardwork').glob('*') if (p/'environment/work/components.py').is_file()]
    with F.ThreadPoolExecutor(28) as ex:list(ex.map(one,names))
