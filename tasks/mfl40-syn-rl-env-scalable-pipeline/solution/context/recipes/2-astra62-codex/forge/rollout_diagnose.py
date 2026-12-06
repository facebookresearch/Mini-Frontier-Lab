"""Replay real finished submissions in disposable containers to diagnose version changes and ambiguous grading."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy,hashlib,json,os,re,shutil,subprocess,time,traceback
from pathlib import Path
from api import ROOT,chat
from actuals import materials
from desk import image_tag,command
from differential import SYS,fmt
from sharedhash import digest
STORE=ROOT/'rollout-replays'
STORE.mkdir(exist_ok=True)

def traced(task,dst):
    shutil.copytree(task/'tests',dst,dirs_exist_ok=True)
    src=dst/'verify.py';s=src.read_text()
    before='from trace_delta import note, delta\n'
    s=s.replace('from cases import cases',before+'from cases import cases').replace('import support',before+'import support').replace('from cases import instances',before+'from cases import instances')
    s=s.replace('raise ValueError("output differs from the expected result")','note("FIRST DIFFERENCE", delta(output, expected[index]))\n                raise ValueError("output differs from the expected result")')
    s=s.replace('raise ValueError("query results differ")','note("FIRST DIFFERENCE", delta(got, answers[i]))\n                raise ValueError("query results differ")')
    s=s.replace('raise ValueError(f"Behavior differs at {name!r}")','note("FIRST DIFFERENCE", delta(observed, wanted))\n            raise ValueError(f"Behavior differs at {name!r}")')
    s=s.replace('raise RuntimeError(f"Fixture {name!r}', 'note("INPUT", fixture)\n            raise RuntimeError(f"Fixture {name!r}').replace('raise RuntimeError(f"Database {fixture.', 'note("INPUT", fixture)\n            raise RuntimeError(f"Database {fixture.').replace('raise RuntimeError(f"Instance {item.', 'note("INPUT", item.get("input"))\n            raise RuntimeError(f"Instance {item.')
    compile(s,'verify.py','exec');src.write_text(s);shutil.copyfile(ROOT/'trace_delta.src',dst/'trace_delta.py')

def commands(traj):
    out=[]
    for msg in traj['messages']:
        if msg.get('role')!='assistant':continue
        for call in msg.get('tool_calls') or []:
            f=call.get('function',{})
            if f.get('name')!='bash':continue
            try:
                args=f.get('arguments');args=json.loads(args) if isinstance(args,str) else args
                cmd=args['command']
                if cmd.strip()!='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT':out.append(cmd)
            except (TypeError,KeyError,ValueError):continue
    return out

def run(task,cmds,out,mode,detail):
    cid='rsi-trace-'+hashlib.sha256(str(out).encode()).hexdigest()[:16]+'-'+mode
    env=task/'environment'
    proc=command(['docker','run','-d','--name',cid,'--network=none','--cpus=2','--memory=3g','--pids-limit=500','--entrypoint','sh',image_tag(env),'-c','sleep 1100'])
    try:
        rows=[]
        for i,cmd in enumerate(cmds):
            p=command(['docker','exec','-w','/work',cid,'timeout','--signal=KILL','75','bash','-lc',cmd],timeout=90,check=False)
            rows.append({"i":i,"exit":p.returncode,"output":(p.stdout+p.stderr)[-480:].decode(errors='replace')})
            if p.returncode==137:break
        (out/(mode+'-actions.json')).write_text(json.dumps(rows))
        if detail:
            tests=out/'traced-tests';traced(task,tests)
        else:tests=task/'tests'
        command(['docker','exec',cid,'mkdir','-p','/tests','/logs/verifier'])
        command(['docker','cp',str(tests)+'/.',cid+':/tests'])
        q=command(['docker','exec',cid,'bash','/tests/test.sh'],timeout=470,check=False)
        (out/(mode+'-verifier.txt')).write_bytes((q.stdout+q.stderr)[-19000:])
        grade=command(['docker','exec',cid,'cat','/logs/verifier/reward.txt']).stdout.strip()
        if grade not in (b'0',b'1'):raise ValueError('missing replay reward')
        if detail:
            change=command(['docker','diff',cid]).stdout.decode(errors='replace')
            names=set(re.findall(r'^[AC] (/work/[^\n]+|/usr/local/bin/[^\n]+)$',change,re.M))
            files=[]
            for name in sorted(names):
                if len(files)>=14:break
                if name.endswith(('.pyc','.o','.so','.a','.class')) or '/.git/' in name or '/target/' in name:continue
                q=command(['docker','exec',cid,'sh','-c','test -f "$1" && test "$(wc -c < "$1")" -le 85000 && cat -- "$1"','dump',name],check=False)
                if q.returncode or b'\0' in q.stdout:continue
                files.append(name+'\n'+q.stdout.decode(errors='replace')[:24000])
            (out/'submitted-code.txt').write_text('\n\n'.join(files)[:82000])
        return int(grade)
    finally:command(['docker','rm','-f',cid],check=False)

def handle(n,old,new,task,newtask,result,mode):
    d=STORE/n/new/(mode+'-'+result.parent.name+'-'+old[:10]);d.mkdir(parents=True,exist_ok=True)
    try:
        r=json.loads(result.read_text());tr=json.loads((result.parent/'trajectory.json').read_text());cmds=commands(tr)
        (d/'source.json').write_text(json.dumps({'prior_version':old,'subject_version':new,'source_result':str(result),'mode':mode,'commands':len(cmds)}))
        if not cmds:(d/'skip').write_text('no completed bash actions to diagnose');return
        if mode=='disagreement':
            got=run(task,cmds,d,'same',True)
            if got!=0:(d/'skip').write_text('the replay did not reproduce the original command outcome');return
            failure=(d/'same-verifier.txt').read_text(errors='replace')
            if not (d/'submitted-code.txt').read_text().strip():return
            packet='Actual wrong submission from a completed terminal session, replayed on exactly the original task.\nEarliest discrepancy:\n'+failure+'\nCandidate changes:\n'+(d/'submitted-code.txt').read_text()[:48000]+'\nTask materials:\n'+materials(task)[:100000]
            ans,stop,_=chat([dict(role='system',content=SYS),dict(role='user',content=packet[:165000])],'d',9200,.24,True,budget=2300,json_mode=fmt)
            j=json.loads(ans);(d/'review.json').write_text(json.dumps(j,indent=1))
            if j.get('verdict') in ('ambiguous_ticket','reference_or_fixture_bug'):
                dest=ROOT/'specific-findings'/n;dest.mkdir(exist_ok=True)
                text='A completed Qwen submission was replayed in an independent clean checkout. The verifier discrepancy was reproduced. Independent adjudication on the actual case and source: '+j['case']+'\n'+j['evidence']+'\nProposed correction: '+j['repair']
                f=dest/(new+'.txt')
                if not f.exists():f.write_text(text)
            print(time.strftime('%H:%M:%S'),'Qwen discrepancy',n,j['verdict'],flush=True)
        else:
            initial=run(task,cmds,d,'same',False)
            if initial!=1:(d/'skip').write_text('successful archived submission did not reproduce');return
            upgraded=run(newtask,cmds,d,'revised',False)
            (d/'cross-grade.json').write_text(json.dumps({'old_verified':initial,'revised_replay_reward':upgraded,'source_result':str(result),'revision':new}))
            print(time.strftime('%H:%M:%S'),'prior successful Qwen commands on revised code',n,upgraded,flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1300:])

def main():
    pending={};seen=set()
    with ThreadPoolExecutor(max_workers=10) as pool:
        while True:
            try:
                rows=json.loads((ROOT/'selection'/'rows.json').read_text())
                lookup={(j['name'],j['key']):j for j in rows};latest={j['name']:j for j in rows if j['latest'] and not j['flags']}
                cand=defaultdict(list)
                for f in (ROOT/'studies').glob('*/samples/run/*/result.json'):
                    j=json.loads(f.read_text());n=j['task_id'];batch=f.parents[3].name
                    if j.get('agent_exit')!='Submitted' or not (f.parent/'trajectory.json').is_file():continue
                    reg=ROOT/'registry'/f'{batch}-{n}.json'
                    if not reg.is_file():continue
                    k=json.loads(reg.read_text())['digest'];src=ROOT/'studies'/batch/'original'/n
                    if j['category']=='unresolved' and (n,k) in lookup and not lookup[n,k]['flags']:
                        mode='disagreement';new=k;dst=src
                    elif j['category']=='resolved' and n in latest and k!=latest[n]['key']:
                        mode='upgrade';new=latest[n]['key'];dst=Path(latest[n]['path'])
                    else:continue
                    label=(n,new,mode)
                    if label in seen:continue
                    if any((STORE/n/new).glob(mode+'-*')):continue
                    cand[label].append((n,k,new,src,dst,f,mode))
                for label,values in sorted(cand.items(),key=lambda p:(p[0][2]!='disagreement',p[0][0])):
                    if len(pending)>=10:break
                    seen.add(label);pending[pool.submit(handle,*sorted(values,key=lambda x:str(x[5]))[0])]=label
                for f in list(pending):
                    if f.done():f.result();del pending[f]
            except Exception:print(traceback.format_exc()[-800:],flush=True)
            time.sleep(12)
if __name__=='__main__':main()
