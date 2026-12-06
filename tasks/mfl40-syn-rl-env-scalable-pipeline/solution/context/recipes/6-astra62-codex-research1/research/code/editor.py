"""Reconcile spurious artifact requests and stale public docstrings found after the original audit."""
from live import *
from audit import footer,material
from profile import profile
from artifactmap import issues,extrarole
from sealing import duplicate_intro
from samplefacts import facts
from resolve import jd
from limitscan import flags_body
from lintpublic import flags
import concurrent.futures as F
for k in ['editready','editmeta','edit-admit','editpool','editwork','editor-review']:(R/k).mkdir(exist_ok=True)
TAB="""Produce the ID mapping for a database migration. Each legacy table has one non-NULL integer old_id per row, unique within that table. Asset natural keys are (type, code); treat NULL as equal to NULL in either position. Each asset maps to the smallest old_id in its group. Remap every inspection's asset_old_id through this asset mapping; use NULL when that key is NULL or has no matching asset. The natural key of an inspection is then (remapped asset ID, date), again with NULLs comparing equal. Map each inspection to the smallest inspection old_id in its group.

Return one row for each original asset or inspection with columns table_name, old_id, new_id. The table names in this report are the literal strings 'asset' and 'inspection'. IDs from one table do not compete with IDs from the other. The required result follows report(db) in /work/model.py."""
def manual_table(p):
    sol=p/'solution/solve.sh';s=sol.read_text();assert 'JOIN asset_mapping am ON' in s
    sol.write_text(s.replace('    JOIN asset_mapping am ON','    LEFT JOIN asset_mapping am ON'))
    for mod in (p/'environment/work/model.py',p/'tests/model.py'):
        mod.write_text(mod.read_text().replace('# assume always present','# Missing references form the NULL group.'))
    ff=p/'tests/fixtures.py';s=ff.read_text();assert 'def cases(' in s
    s=s.replace('def cases(','def original_cases(',1)+'''
def cases(seed):
    yield from original_cases(seed)
    yield {'legacy_assets': [[8,'pump',None],[4,'pump',None]], 'legacy_inspections': [[5,999,'2024-03-01'],[2,None,'2024-03-01'],[6,8,None],[7,4,None],[14,444,None]]}
''';ff.write_text(s)
def special(p,alleg):
    s=p.name;m=method(s);f=footer(m,s);tmp=R/'editwork'/s;rv=R/'editor-review'/s;rv.mkdir(exist_ok=True);orig=digest(p)
    try:
        if not tmp.is_dir():shutil.copytree(p,tmp)
        old=(p/'instruction.md').read_text();doub=old.count(f)>1;current='\n\n'.join(z.strip() for z in old.split(f) if z.strip());g={};why=''
        ev='Concrete inconsistencies, which may include false positives:\n'+json.dumps(alleg)[:4900]+'\nMeasured actual input facts: '+json.dumps(facts(p))[:5900]
        only=doub and len(alleg)==1 and alleg[0]=='exact repeated deployment paragraphs'
        if s=='table-swap-migration':
            manual_table(tmp);ticket=TAB;why='Fixed orphan inspection handling, stated the NULL grouping, and added a targeted missing/NULL-reference regression.'
        elif only:ticket=current;why='Removed only a duplicate copy of the fixed host contract.'
        else:
            msg="""Edit a materialized developer task to remove confirmed ambiguity about its promised domain, artifact paths or author/solver role. Compare the actual real checkout, code, examples, generated inputs and verifier. The only additional domain text needed is a professional concise issue; the fixed deployment footer provided already states exact requested files and protocol. Never ask the engineer to write a fixture generator, reference implementation, or edit a supplied model when the real deliverable differs. State all pertinent domain fields, guarantees, cut points and semantic choices, avoid invented bounds/corpus-specific narrowing. An alleged contradiction may be false; distinguish it. DROP if a defect in behavior cannot be repaired in words. Return status WRITE or DROP, ticket (complete domain issue WITHOUT host footer), evidence."""
            j=read(rv/'author.json') or jd(msg,ev+'\nFIXED FOOTER:\n'+f+'\nPROJECT:\n'+material(p),['status','ticket','evidence'],limit=6600)
            js(rv/'author.json',j);why=j['evidence']
            if j['status'].strip().upper()!='WRITE':
                js(R/'editmeta'/(s+'.json'),dict(s=s,method=m,ok=False,orig=orig,why=why));return
            ticket=j['ticket'].strip().split(f,1)[0].strip()
        assert len(ticket)>120 and not flags(ticket)
        (tmp/'instruction.md').write_text(ticket+'\n\n'+f+'\n');doc=duplicate_intro(tmp,m)
        if issues(tmp,m,f) or extrarole(ticket):raise ValueError('unresolved ghost artifact or editorial role')
        if only and not doc and (R/'finalpool'/s).exists() and any(read(R/z/(s+'.json'),{}).get('dg')==orig and read(R/z/(s+'.json'),{}).get('ok') for z in ['ready-admit','seal-admit','derive-admit','up-admit','clarify-admit']):
            v={'status':'PASS','evidence':'The prior audited, admitted hash had an exact repeated deployment paragraph. Only that redundant text was removed; no behavioral promise or code changed.'}
        else:
            g=profile(tmp,'q')
            msg="""Review the completed engineering issue, not the prior reviewers. It must plainly name its real deliverables; its input/output promises must agree with every actual fixture, source and executable reference. Check the new text for the original issue, stale docstrings, time budgets, false guarantees and missing values/ties. Do not require an optional helper, misquote standard behavior or excuse substantive mismatch on the ground that a few tests pass. A public function can specify precise semantics if the ticket explicitly says so. PASS or DROP. Include an actual observation with your decision."""
            v=read(rv/'final.json') or jd(msg,ev+'\nExplicit-promise guard on new publication: '+json.dumps(g)[:2100]+'\nFinal actual project:\n'+material(tmp),['status','evidence'],limit=6800)
        js(rv/'final.json',v);ok=v['status'].strip().upper()=='PASS';dg=digest(tmp)
        if ok and not (R/'editready'/s).exists():shutil.copytree(tmp,R/'editready'/s)
        js(R/'editmeta'/(s+'.json'),dict(s=s,method=m,ok=ok,orig=orig,dg=dg,route='path-and-doc-reconciliation',why=why,review=v['evidence'],duplicate_removed=doub,doc_updated=doc,profile_flags=len(g.get('bad',[]))));print('EDITOR',s,ok,doub,doc,flush=True)
    except Exception:(rv/'error').write_text(traceback.format_exc()[-950:])
def collect():
    sel=read(R/'selection/manifest.json',{}).get('rows',[]);paths={x['s']:Path(x['path']) for x in sel}
    for rd in ('editpool','clarifypool','uppool','sealpool','derivepool','finalpool','admitted'):
        for z in (R/rd).glob('*'):
            if z.name not in paths and (z/'instruction.md').is_file():paths[z.name]=z
    for nm in ('table-swap-migration','svn-mergeinfo-algebra','combinatorial-partition-enumerator','bounded-bend-routing-through-obstacles'):
        if nm not in paths:
            for rd in ('clarifypool','sealpool','derivepool','finalpool','admitted'):
                if (R/rd/nm).is_dir():paths[nm]=R/rd/nm;break
    arr=[]
    for s,p in paths.items():
        if (R/'editmeta'/(s+'.json')).is_file():continue
        m=method(s);ft=footer(m,s);raw=(p/'instruction.md').read_text();pr=issues(p,m,ft);role=extrarole(raw)
        why=[a+': '+l for a,l in pr]+role
        dg=digest(p);x=read(R/'critique-rulings'/s/(dg+'.json'),{})
        if x.get('status')=='DROP':why.append(x.get('evidence','confirmed conflict'))
        if raw.count(ft)>1:why.append('exact repeated deployment paragraphs')
        if s=='table-swap-migration' and p.parent.name!='editpool':why.append('Independent orphan input yields missing inspection row.')
        if why:arr.append((s!='table-swap-migration',not bool(pr or role),len(why)==1 and why[0]=='exact repeated deployment paragraphs',s,p,why))
    return sorted(arr)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(29);seen=set()
    while True:
        try:
            for a,b,c,s,p,why in collect():
                if ex._work_queue.qsize()>43:break
                if s not in seen:seen.add(s);ex.submit(special,p,why)
        except Exception:traceback.print_exc()
        time.sleep(14)
