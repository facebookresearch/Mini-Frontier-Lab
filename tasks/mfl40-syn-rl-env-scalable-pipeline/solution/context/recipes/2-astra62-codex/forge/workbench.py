"""Iterative author repairs against a real substrate checkout and real execution diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib,json,os,re,shutil,subprocess,sys,time,traceback
from pathlib import Path
from api import ROOT,chat
from base import ensure
from desk import command
from refine import kindof,serialized
from sections import parse
from sharedhash import digest
STORE=ROOT/'term-repairs';STORE.mkdir(exist_ok=True)
TOOLS=['repo_driver.py','repo_support.py','repo_capture.py','driver.tpl','capture.py','capture_extra.py','plan_driver.tpl','plan_capture.py','sql_driver.tpl','sql_capture.py']
FILEKEY={'TICKET':'TICKET.md','PROGRAM':'program.py','SCENARIOS':'cases.py','COMPANION':'companion.py','BASELINE':'baseline.py','CONTRACT':'contract.py','SCHEMA':'schema.sql'}
SYS="""You are maintaining an ORIGINAL terminal software-engineering training environment. An earlier version did not execute correctly. You have a real disposable authoring container on the correct offline Linux runtime. Modify the actual files under /author using shell commands. The task's public contract and real working reference and private behavioral verifier must agree and the untouched starter must fail. Preserve and repair the actual substantive software engineering challenge in the original brief. Do not weaken a requirement to manufacture a passing test. Do not hardcode fixture IDs, outputs, counts or observed reward; do not touch /tooling or modify the executor; never copy the reference into a private test or the public starter, and do not change build dependencies absent from the image. Repair incorrect fixture inputs/assumptions, actual reference bugs, public claims, and broken integration as appropriate. Replace broken compiler invocation/consumer code with concrete user-facing typed behavior and independent crafted/seeded regression inputs. For any algorithmic disagreement reason about correctness before changing a test. Every mandatory interface/field/error/ordering checked must be stated in TICKET.md or an explicitly normative *public* source. No author-side packaging paths or testing instructions about unavailable files in TICKET.md. Prefer the smallest effective source change.\nThe shell always starts in /author. 'preview-task ref' resets /work,/tests from /author and evaluates the whole reference with the packaging consumer. For CLI, planner, perf and SQL, 'preview-task input N' shows a fixture; 'preview-task case N' runs it. For repo, 'preview-task start' runs the unmodified checkout through exactly the same probes; a differing output digest or an error is expected. All changes to /work and /tests are disposable. Each command has a time budget. Use normal shell, cat, python3 heredocs, awk, sed, compiler/solver help as needed. Repo authoring layout: project/ is copied into /work; fixed/ overlays those relative paths only for reference; test/scenarios.py runs observations(box) in the resulting writable checkout. Use the existing support.run and actual public paths, never copy a fixed/ tree in a test. Private side clients are read with Path(__file__).with_name, then written into box. List any NEW file for the repo in include-new.txt; edits to original files are always exported. Other families have public TICKET.md, program.py (program.sql for SQL), cases.py and sometimes companion.py, contract.py or baseline.py. Your properly exported code will be rebuilt and mechanically/independently judged outside this container. Respond with JSON {action: shell or finish, command: an actual bash command string}. Combine related edits in single commands. When satisfied choose finish. If a fix is obvious, patch it and run preview-task in the same action."""
FMT={'type':'json_schema','json_schema':{'name':'author_terminal_action','schema':{'type':'object','properties':{'action':{'type':'string','enum':['shell','finish']},'command':{'type':'string'}},'required':['action','command'],'additionalProperties':False}}}
def choose_src(n):
    kind,raw=kindof(n);v=ROOT/'revisions'/n
    active=sorted((ROOT/'rescue'/n).glob('pass-*/merged.txt'))
    candidates=active+sorted(v.glob('r2-*/merged.txt'),reverse=True)
    if active: candidates=[active[-1]]+sorted(v.glob('r2-*/merged.txt'),reverse=True)
    candidates.append(raw)
    for f in candidates:
        parts=parse(f.read_text())
        if 'TICKET' not in parts:continue
        if kind=='repospec' and not any(k.startswith('FILE fixed/') for k in parts):continue
        return kind,parts,f
    raise ValueError('no usable source')
def show(s,limit=6200):
    return s if len(s)<=limit else s[:limit//3]+'\n...\n'+s[-(limit-limit//3):]
def work(n,issue=None):
    dest=ROOT/'reviewed'/n;lock=ROOT/('improvelocks' if issue else 'refinelocks')/n
    try:lock.mkdir()
    except FileExistsError:return
    cid=None;d=(ROOT/'post-repairs'/n/issue['key'] if issue else STORE/n);d.mkdir(parents=True,exist_ok=True)
    try:
        if issue:
            if not dest.is_dir() or digest(dest)!=issue['key']:return
            kind=(ROOT/'queue'/n).read_text().strip();source=ROOT/'revisions'/n/'final.txt';base=parse(source.read_text())
            (d/'request.txt').write_text(issue['detail'])
        else:
            if dest.exists():return
            kind,base,source=choose_src(n)
        namefile=dict(FILEKEY)
        if kind=='sql_prompt':namefile['PROGRAM']='program.sql'
        files={}
        for key,s in base.items():
            name=namefile.get(key) or (key[5:] if key.startswith('FILE ') else None)
            if name and not Path(name).is_absolute() and '..' not in Path(name).parts:
                files[name]=s
        src=d/'author';src.mkdir(exist_ok=True)
        for name,s in files.items():
            q=src/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(s)
            if s.startswith('#!'):q.chmod(0o755)
        toolbox=d/'tooling';toolbox.mkdir(exist_ok=True)
        for tool in TOOLS:shutil.copy(ROOT/tool,toolbox/tool)
        shutil.copy2(ROOT/'workbench-tools/export-source.py',toolbox/'export-source.py')
        (toolbox/'files.json').write_text(json.dumps(sorted(files)))
        profile=(ROOT/'profiles'/n).read_text().strip() if kind in ('repospec','plan_prompt') else 'py'
        image=ensure(profile);cid=('rsi-postbench-' if issue else 'rsi-workbench-')+hashlib.sha256(n.encode()).hexdigest()[:18]
        command(['docker','run','-d','--network=none','--name',cid,'--cpus=2','--memory=2200m','--pids-limit=350','-e','AUTHOR_SLUG='+n,'-e','AUTHOR_KIND='+kind,'-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','--entrypoint','sh',image,'-c','sleep 4500'])
        command(['docker','cp',str(src)+'/.',cid+':/author']);command(['docker','cp',str(toolbox)+'/.',cid+':/tooling']);command(['docker','cp',str(ROOT/'workbench-tools/preview-task'),cid+':/usr/local/bin/preview-task'])
        def shell(code,seconds=145):
            try:
                q=command(['docker','exec','-w','/author',cid,'timeout','--signal=KILL',str(seconds),'bash','-lc',code],timeout=seconds+8,check=False)
                return 'Exit '+str(q.returncode)+'\n'+show((q.stdout+q.stderr).decode(errors='replace'),6800)
            except subprocess.TimeoutExpired:return 'Shell command reached executor timeout.'
        def package():
            output=command(['docker','exec',cid,'python3','/tooling/export-source.py'],timeout=25).stdout
            changed=json.loads(output);inv={v:k for k,v in namefile.items()}
            new={inv.get(fname,'FILE '+fname):body for fname,body in changed.items()}
            blob=d/'patched.txt';blob.write_text(serialized(new))
            packed=d/'ready'
            if (packed/n).exists():shutil.rmtree(packed/n)
            q=subprocess.run([sys.executable,str(ROOT/'build_one.py'),kind,n,str(blob),str(packed),str(d/'build')],capture_output=True,timeout=450)
            if q.returncode:return 'Separate clean packaging failed:\n'+show((q.stderr+q.stdout).decode(errors='replace'),3800)
            ver=ROOT/'revisions'/n;ver.mkdir(exist_ok=True)
            if issue:
                if digest(packed/n)==issue['key']:return 'No change to the installation. Address the reported condition in /author.'
                check=d/('check-'+str(time.time_ns()));taskset=check/'tasks';taskset.mkdir(parents=True)
                shutil.copytree(packed/n,taskset/n)
                with (check/'driver.log').open('w') as log:
                    subprocess.run(['bash','/app/harness/check_tasks.sh',str(taskset),'','1'],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                from selection import qualified
                receipt=check/'check_results'/n/'task.json'
                if not receipt.exists():return 'Official validation did not finish: '+(check/'driver.log').read_text()[-1200:]
                r=json.loads(receipt.read_text())
                if not qualified(r):
                    out='Actual official validation: oracle '+str(r.get('oracle'))+'; untouched '+str(r.get('nop'))+'; reproduced '+str(r.get('regrade'))+'; errors '+str(r.get('errors'))
                    for f in (check/'check_results'/n).rglob('test-output.txt'):
                        if 'oracle' in str(f) and f.stat().st_size:out+='\n'+f.read_text(errors='replace')[-1350:];break
                    return out
                if digest(dest)!=issue['key']:return 'Published checkout changed concurrently.'
                shutil.copy2(ver/'final.txt',d/'prior-source.txt');os.rename(dest,d/'previous')
            shutil.copy2(blob,ver/'final.txt')
            (ver/'record.json').write_text(json.dumps({'kind':kind,'authoring':'real terminal repair','parent':str(source)}))
            if not dest.exists():os.rename(packed/n,dest)
            (d/'done').write_text(digest(dest));print(time.strftime('%H:%M:%S'),'terminal recovered',kind,n,flush=True)
            return None
        obs=shell('preview-task ref')
        (d/'initial.log').write_text(obs)
        if issue and kind=='repospec':
            obs+='\nOriginal fully untouched checkout:\n'+shell('preview-task start')
        if not issue and obs.startswith('Exit 0\n'):
            err=package()
            if not err:return
            obs=err
        intro='Original request: '+(ROOT/'ideas'/n).read_text()+'\nAuthor family '+kind+'; installed profile '+profile+'. Files LOCAL TO /author:\n'+'\n'.join(sorted(files))+'\n\nTask source snapshot:\n'+show(serialized(base),101000)+'\n\nActual initial run of preview-task ref:\n'+obs
        if issue:
            intro+='\n\nTHE SPECIFIC OUTSTANDING REQUIREMENT you must fix:\n'+issue['detail']
        messages=[dict(role='system',content=SYS),dict(role='user',content=intro)]
        for i in range(13):
            answer,stop,usage=chat(messages,'d',10500,.34,True,budget=1700,json_mode=FMT)
            (d/f'action-{i}.json').write_text(answer)
            try:j=json.loads(answer);action=j['action'];cmd=j['command']
            except (ValueError,KeyError):messages.append(dict(role='user',content='Your JSON could not be parsed. Submit one complete action.'));continue
            if action=='finish':
                err=package()
                if err is None:return
                out=err
            else:
                out=shell(cmd)
                if out.startswith('Exit 0\n') and 'preview-task ref' in cmd and ('Full reference corpus executed.' in out or 'distinct values. SHA256:' in out):
                    err=package()
                    if err is None:return
                    out+='\n'+err
            (d/f'observation-{i}.txt').write_text(out)
            messages.extend([dict(role='assistant',content=answer),dict(role='user',content='Actual shell observation:\n'+out)])
            if sum(len(m['content']) for m in messages)>175000:
                messages=messages[:2]+messages[-8:]
        (d/'exhausted').write_text('No successful clean package after terminal repair session.')
    except Exception:(d/'error').write_text(traceback.format_exc()[-1800:])
    finally:
        if cid:command(['docker','rm','-f',cid],check=False)
        lock.rmdir()
def main():
    live={};seen=set()
    with ThreadPoolExecutor(max_workers=44) as pool:
        while True:
            todo=[]
            for f in (ROOT/'progress').glob('*.error'):
                n=f.stem
                if n in seen or (STORE/n).exists() or (ROOT/'reviewed'/n).exists() or (ROOT/'refinelocks'/n).exists():continue
                v=ROOT/'revisions'/n
                kind=(ROOT/'queue'/n).read_text().strip() if (ROOT/'queue'/n).is_file() else ''
                if not kind:continue
                # Real constructive planners and native projects benefit most from tool/runtime feedback.
                priority=(0 if (ROOT/'rescue'/n/'exhausted').exists() or 'KeyError:' in f.read_text()[-180:] else 1 if (v/'r2-exhausted').exists() else 2,
                          0 if kind=='plan_prompt' else 1 if kind=='repospec' else 2, hashlib.sha256(n.encode()).digest())
                todo.append((priority,n))
            for _,n in sorted(todo):
                if len(live)>=44:break
                seen.add(n);live[pool.submit(work,n)]=n
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(8)
if __name__=='__main__':main()
