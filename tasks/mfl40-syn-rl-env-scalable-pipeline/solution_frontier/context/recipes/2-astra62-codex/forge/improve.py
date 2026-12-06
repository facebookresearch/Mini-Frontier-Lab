import concurrent.futures as F,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from api import ROOT,chat
from sharedhash import digest
from sections import parse
from refine import serialized,kindof
from rollstats import getstats
def go(t,version,mode,issues):
    src=ROOT/'revisions'/t/'final.txt'
    if not src.is_file():return
    job=ROOT/'upgrades'/t/version
    if (job/'finished').is_file() or (job/'exhausted').is_file():return
    lock=ROOT/'improvelocks'/t
    try:lock.mkdir()
    except FileExistsError:return
    try:
        job.mkdir(parents=True,exist_ok=True)
        (job/'reason.txt').write_text(mode+'\n'+issues)
        kind,_=kindof(t);base=parse(src.read_text())
        system=(ROOT/'refine_prompt').read_text()
        auth=(ROOT/kind).read_text()
        if kind in ('source_prompt','perf_prompt'):auth+='\n'+(ROOT/'scenario_prompt').read_text()
        if kind=='repospec':
            profile=(ROOT/'profiles'/t).read_text()
            auth+='\nInstalled profile '+profile+' '+json.loads((ROOT/'pip_profiles.json').read_text()).get(profile,'')
        brief=(ROOT/'ideas'/t).read_text()
        if kind=='plan_prompt':auth+='\n'+(ROOT/'plan_cases_prompt').read_text()
        if mode=='hard':
            directive=('This task currently runs but is too easy for experienced agents. Make one substantial domain-faithful extension to its central mechanism, demanding a different level of reasoning or systems debugging. '
            'Examples include exact two-way version compatibility, interacting nonlocal invariants, a true compiled or binary format, ambiguity analysis over all feasible reconstructions, optimality with large non-greedy instances, or a real subtle lifecycle transition. Choose the most appropriate for this specific problem. '
            'Do not bolt on an unrelated feature or make it hard through ambiguous text, arbitrary formatting or arbitrary time limits. Include full clear spec, general solution and multiple distinguishing cases for the new behavior. Preserve earlier meaningful cases. '
            'Include at least four crafted and four seeded cases that defeat common partial solutions for the extension, all clearly covered by the revised spec. Prefer a richer central computation or a real inverse/migration over another cosmetic output. If a baseline or companion is part of the public contract keep it internally consistent. For a repair repo supply a genuine failing starting version and distinguish it in tests.')
        elif mode=='mechanical':
            directive='The OFFICIAL repeated admission failed. Fix the underlying issue at the source. If untouched passes, inspect the starter vs corrected code and exercise a real required regression, or implement a meaningful missing feature which the starter lacks. If solved results differ at re-grade/over time, eliminate fixture dependence on wall clock, temporary paths, pointer addresses, undefined behavior or unstable ordering. Preserve exact semantic coverage. If it is an environment/build problem, use the installed profile and provided test helpers. No bypasses.'
        else:
            directive='A second, independent reviewer examined this task and reported the concrete defects below. Verify each against the actual sources, correct real mismatches in ticket/reference/fixtures and leave correct behavior intact. Add a differentiating legitimate test for any central untested feature, or drop only incidental optional claims. If a reported issue is factually mistaken, retain the correct behavior and clarify the contract. Avoid cosmetic rewrites.'
        first=issues
        for i in range(4):
            p=job/f'p{i}';p.mkdir(exist_ok=True)
            msg=f"Task {t}. Technical brief: {brief}\n{directive}\n\nSpecific evidence/diagnostic:\n{issues}\n\nTask authoring API:\n{auth}\n\nCurrent package:\n{serialized(base)}"
            text,reason,usage=chat([dict(role='system',content=system),dict(role='user',content=msg)],'d',19500,0.36,True)
            (p/'response.txt').write_text(text)
            patch=parse(text)
            if not patch or reason!='stop' or ('TICKET' not in patch and 'TICKET' not in base):
                issues=first+'\nYour previous response lacked a complete ticket or ended early. Use exact markers and omit all unchanged files except the ticket.';continue
            for k,v in patch.items():
                if v.strip() in ('DELETE','REMOVE') and k.startswith('FILE '):base.pop(k,None)
                else:base[k]=v
            raw=serialized(base);rawpath=p/'updated.txt';rawpath.write_text(raw)
            dest=p/'built'
            result=subprocess.run([sys.executable,str(ROOT/'build_one.py'),kind,t,str(rawpath),str(dest),str(p/'work')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if result.returncode:
                issues=first+'\nAdditional actual execution failure in the revised bundle:\n'+result.stdout.decode(errors='replace')[-3200:]
                (p/'error').write_text(issues)
                continue
            current=ROOT/'reviewed'/t
            if digest(current)!=version:
                (job/'finished').write_text('Another revision was already selected');return
            if digest(dest/t)==version:
                (job/'finished').write_text('No content changes returned');return
            old=job/'previous'
            os.rename(current,old)
            os.rename(dest/t,current)
            shutil.copyfile(src,job/'previous.txt')
            src.write_text(raw)
            (job/'finished').write_text(digest(current))
            print(time.strftime('%H:%M:%S'),'UPGRADED',mode,t,i+1,flush=True)
            return
        (job/'exhausted').write_text(issues)
        print(time.strftime('%H:%M:%S'),'unfixed',mode,t,flush=True)
    except Exception:
        (job/'worker.error').write_text(traceback.format_exc()[-2400:]);print('improve crash',t,flush=True)
    finally:lock.rmdir()
def main():
    running={};seen=set()
    with F.ThreadPoolExecutor(max_workers=48) as pool:
        while True:
            todo=[]
            stats=getstats()
            for t in sorted((ROOT/'reviewed').iterdir()):
                if t.name.startswith('.') or not(t/'task.toml').is_file():continue
                version=digest(t)
                if version in seen:continue
                job=ROOT/'upgrades'/t.name/version
                if (job/'finished').exists() or (job/'exhausted').exists():continue
                older=ROOT/'upgrades'/t.name
                n=sum(1 for x in older.glob('*/finished') if x.is_file()) if older.exists() else 0
                rec=ROOT/'checkbooks'/(t.name+'.json')
                if not rec.exists():continue
                c=json.loads(rec.read_text())
                if c['hash']!=version:continue
                if not c['success'] and n<4:
                    failure=ROOT/'checkbooks'/(t.name+'.failure')
                    reasons=failure.read_text()[-3200:] if failure.exists() else 'Mechanical reference/untouched check failed.'
                    if failure.exists() and '"nop_fail": false' in failure.read_text():reasons='Untouched state already earns reward 1.\n'+reasons
                    todo.append((0,t.name,version,'mechanical',reasons));continue
                if not c['success']:continue
                q=ROOT/'qa'/t.name/(version+'.json')
                val=json.loads(q.read_text()) if q.exists() else {}
                if val.get('decision')=='repair' and n<3:
                    todo.append((1,t.name,version,'quality','\n'.join(val['issues'])));continue
                vals=list(stats.get((t.name,version),{}).values())
                if vals.count('S')>=3 and n<3:
                    todo.append((2,t.name,version,'hard','At least three completed local Qwen agent attempts solved the current version.'))
            for _,name,h,mode,why in sorted(todo):
                if len(running)>=48:break
                seen.add(h);running[pool.submit(go,name,h,mode,why)]=name
            for f in list(running):
                if f.done():f.result();del running[f]
            time.sleep(5)
if __name__=='__main__':main()
