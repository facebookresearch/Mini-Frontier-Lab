import ast
import collections,concurrent.futures as F
import hashlib,json,os,re,shutil,subprocess,time,traceback
from pathlib import Path
from api import ROOT,chat
from desk import command,image_tag
from sharedhash import digest
from actuals import public
from compare_changes import trial
from passing_counterexamples import run as add_probe

STORE=ROOT/'line-coverage';STORE.mkdir(exist_ok=True)
LEAVES=(ast.Return,ast.Assign,ast.AugAssign,ast.Expr,ast.Raise,ast.Continue,ast.Break)
def subjects(t):
    exe=t/'solution'/t.name
    if exe.is_file() and 'python' in exe.read_text(errors='replace').splitlines()[0]:return {'/usr/local/bin/'+t.name:exe}
    base=t/'solution/fixed'
    return {str(p.relative_to(base)):p for p in base.rglob('*.py') if p.stat().st_size<105000}

def coverage(t,k):
    d=STORE/t.name/k;d.mkdir(parents=True,exist_ok=True)
    cid='rsi-linecov-'+k[:18]
    try:
        code=subjects(t)
        conf={'executable':next((x for x in code if x.startswith('/usr/local/bin/')),None),'checkout':[x for x in code if not x.startswith('/')]}
        cp=d/'config.json';cp.write_text(json.dumps(conf))
        command(['docker','run','-d','--name',cid,'--cpus=2','--memory=3g','--pids-limit=450','--network=none','--entrypoint','sh',image_tag(t/'environment'),'-c','sleep 800'])
        try:
            command(['docker','exec',cid,'mkdir','-p','/tests','/solution','/opt','/tmp/task-hits'])
            command(['docker','exec',cid,'chmod','1777','/tmp/task-hits'])
            command(['docker','cp',str(t/'solution')+'/.',cid+':/solution'])
            command(['docker','exec',cid,'bash','/solution/solve.sh'],timeout=120)
            command(['docker','exec',cid,'rm','-rf','/solution'])
            dest=command(['docker','exec',cid,'python3','-c','import site;print(site.getsitepackages()[0])']).stdout.decode().strip()
            command(['docker','cp',str(cp),cid+':/opt/task-coverage.json'])
            command(['docker','cp',str(ROOT/'site_line_coverage.src'),cid+':'+dest+'/sitecustomize.py'])
            command(['docker','cp',str(t/'tests')+'/.',cid+':/tests'])
            r=command(['docker','exec',cid,'bash','/tests/test.sh'],timeout=570,check=False)
            reward=command(['docker','exec',cid,'cat','/logs/verifier/reward.txt']).stdout.strip()
            if reward!=b'1':
                (d/'error').write_text('instrumented run did not pass\n'+(r.stdout+r.stderr)[-800:].decode(errors='replace'));return
            command(['docker','cp',cid+':/tmp/task-hits/.',str(d/'hits')])
        finally:command(['docker','rm','-f',cid],check=False)
        covered=collections.defaultdict(set)
        for f in (d/'hits').glob('*.json'):
            for ident,lines in json.loads(f.read_text()).items():covered[ident].update(lines)
        untested={};total=0;covered_count=0
        for ident,p in code.items():
            if ident not in covered:continue
            s=p.read_text();tree=ast.parse(s);ls=s.splitlines()
            interesting={}
            for node in ast.walk(tree):
                if isinstance(node,LEAVES) and not (isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str)):
                    interesting[node.lineno]=ls[node.lineno-1].strip()[:240]
            counts=len(interesting);hits=interesting.keys() & covered[ident];total+=counts;covered_count+=len(hits)
            if interesting.keys()-hits:
                untested[ident]={i:interesting[i] for i in sorted(interesting.keys()-hits)}
        (d/'coverage.json').write_text(json.dumps({'total':total,'covered':covered_count,'unreached':untested}))
    except Exception:(d/'error').write_text(traceback.format_exc()[-1200:])

PROMPT="""You have engineering acceptance tests and actual dynamic line coverage for the verified reference program. Find a *substantive, expressly required* behavior for which a named statement was NEVER EXECUTED during the tests. Legitimate code may be unexecuted: input validation outside the domain, debugging, assertions, convenience CLI paths, unreachable code or alternate implementations of the same feature need no new test. Do not select those. Only choose a location if you can describe a specific valid input and expected consequence directly from the supplied public behavior. Prefer normal successful inputs, publicly supported lifecycle transitions, file representation variants or interacting domain boundaries. A large table/algorithm may be present for unsupported data; respect actual public bounds. Only use a statement listed among the uncovered locations. If no concrete opportunity, applicable=false. Return file, line, and a concise but precise challenge fixture construction including why the public rule mandates this branch, even if a correct implementation could solve it another way."""
FMT={'type':'json_schema','json_schema':{'name':'coverage_case','schema':{'type':'object','properties':{'applicable':{'type':'boolean'},'file':{'type':'string'},'line':{'type':'integer'},'rule':{'type':'string','maxLength':1300}},'required':['applicable','file','line','rule'],'additionalProperties':False}}}
def probe(t,k):
    d=STORE/t.name/k;log=d/'probe';log.mkdir(exist_ok=True)
    try:
        c=json.loads((d/'coverage.json').read_text());code=subjects(t)
        src='\n'.join('FILE '+name+'\n'+p.read_text()[:35000] for name,p in code.items())
        inp=public(t)[:44000]+'\nReference source (line 1 begins after each FILE heading)\n'+src[:76000]+'\nNever-reached executable statements (file to line number and source):\n'+json.dumps(c['unreached'])[:18000]
        ans,stop,u=chat([dict(role='system',content=PROMPT),dict(role='user',content=inp)],'d',6300,.26,True,budget=1600,json_mode=FMT)
        j=json.loads(ans);(log/'proposal.json').write_text(json.dumps(j,indent=1))
        path=j['file'];line=j['line']
        if not j['applicable'] or str(line) not in c['unreached'].get(path,{}):return
        changes=log/'alternative/changes'
        if path.startswith('/usr/local/bin/'):
            changed=changes/path.lstrip('/');changed.parent.mkdir(parents=True,exist_ok=True)
        else:
            shutil.copytree(t/'solution/fixed',changes/'work',dirs_exist_ok=True);changed=changes/'work'/path
        s=code[path].read_text();tree=ast.parse(s);replaced=[]
        class Mutate(ast.NodeTransformer):
            def visit(self,node):
                if not replaced and isinstance(node,LEAVES) and node.lineno==line:
                    replaced.append(node);return ast.copy_location(ast.Raise(exc=ast.Call(func=ast.Name(id='NotImplementedError',ctx=ast.Load()),args=[ast.Constant(value='unsupported operation')],keywords=[]),cause=None),node)
                return super().visit(node)
        altered=Mutate().visit(tree)
        if not replaced:return
        changed.write_text((s.splitlines()[0]+'\n' if s.startswith('#!') else '')+ast.unparse(altered)+'\n')
        if s.startswith('#!'):changed.chmod(0o755)
        alt=trial(changes,t,'rsi-covermut-'+k[:18],'independent',log)
        (log/'prior_reward').write_text(str(alt))
        if alt!=1:return
        if digest(ROOT/'reviewed'/t.name)!=k:return
        add_probe(t,k,0,alternative=log/'alternative',location=log/'new-case',target_clause=j['rule'])
        print(time.strftime('%H:%M:%S'),t.name,(log/'new-case/status').read_text() if (log/'new-case/status').exists() else 'fixture checked',flush=True)
    except Exception:(log/'error').write_text(traceback.format_exc()[-1200:])

def main():
    live={};review={};seen=set();tested=set()
    with F.ThreadPoolExecutor(max_workers=12) as cpu,F.ThreadPoolExecutor(max_workers=20) as gpu:
        while True:
            try:
                rows=json.loads((ROOT/'selection/rows.json').read_text())
                for row in sorted(rows,key=lambda r:(r['desk']!=1,-r['score'])):
                    n,k=row['name'],row['key'];t=Path(row['path']);d=STORE/n/k
                    if row['flags'] or not row['latest'] or not subjects(t):continue
                    if len(live)<12 and k not in seen and not d.exists():
                        seen.add(k);live[cpu.submit(coverage,t,k)]=n
                    if len(review)>=20 or k in tested or not (d/'coverage.json').is_file() or (d/'probe').exists() or (ROOT/'improvelocks'/n).exists():continue
                    c=json.loads((d/'coverage.json').read_text())
                    old=ROOT/'cross-inputs'/n/k
                    if c['total']<8 or not c['unreached'] or any((ROOT/'cross-inputs'/n).glob('*/*/installed')) or any((STORE/n).glob('*/probe/new-case/installed')):continue
                    tested.add(k);review[gpu.submit(probe,t,k)]=n
                for group in (live,review):
                    for f in list(group):
                        if f.done():f.result();del group[f]
            except Exception:print(traceback.format_exc()[-800:],flush=True)
            time.sleep(5)
if __name__=='__main__':main()
