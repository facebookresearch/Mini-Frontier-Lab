from api import ROOT,chat
from sections import parse
from refine import serialized
import ast,concurrent.futures as F,json,os,re,subprocess,sys,time,traceback
def generate(row):
    name,brief=row.split('|',1)
    d=ROOT/'artifact-work'/name;d.mkdir(exist_ok=True)
    target=ROOT/'rawrepo'/(name+'.txt')
    if target.exists():return
    entry=name.replace('-','_')
    (ROOT/'ideas'/name).write_text(brief)
    (ROOT/'queue'/name).write_text('repospec')
    (ROOT/'profiles'/name).write_text('py')
    for att in range(4):
        try:
            src=d/'author.txt'
            if not src.exists():
                msg=f'Name {name}; file to implement {entry}.py. Technical brief: {brief}'
                prompt=(ROOT/'abi-author').read_text().replace('NAME.py',entry+'.py')
                text,stop,usage=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],'d',18500,0.56,True,budget=3900)
                parts=parse(text)
                if not {'TICKET','PROGRAM','COMPANION'}<=set(parts) or stop!='stop':raise ValueError('missing initial bodies or truncated')
                for k in ('PROGRAM','COMPANION'):compile(parts[k],k,'exec')
                tree=ast.parse(parts['COMPANION'])
                if {x.name for x in tree.body if isinstance(x,ast.FunctionDef)}.issuperset({'validate','target_result','source_result'}) is False:raise ValueError('missing runtime API')
                if any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('exec','eval','__import__','compile') for node in ast.walk(tree)):raise ValueError('invalid executable contract operation')
                src.write_text(serialized(parts))
            parts=parse(src.read_text())
            prompt=(ROOT/'abi-cases').read_text()
            txt,stop,usage=chat([dict(role='system',content=prompt),dict(role='user',content=src.read_text())],'d',14000,0.48,True,budget=2600)
            fs=parse(txt)
            if 'SCENARIOS' not in fs or stop!='stop':raise ValueError('incomplete independent fixtures')
            compile(fs['SCENARIOS'],'sources.py','exec')
            (d/'sources.py').write_text(fs['SCENARIOS'])
            driver=(ROOT/'abi_driver.src').read_text().replace('__PROGRAM__',entry)
            info=('The checkout contains runtime.py, the executable specification. The source artifact is a JSON file. '
                  f'Run `python3 /work/{entry}.py SOURCE.json` to print the target JSON artifact. '
                  'Compare the results returned by source_result and target_result on the same probe. '
                  'validate(source, artifact) checks the target representation.\n')
            ticket=parts['TICKET'].rstrip()
            if '/work/'+entry+'.py' not in ticket:ticket=f'Implement `/work/{entry}.py`.\n\n'+ticket
            demo=''
            # Execute only the fixture generator in a disposable substrate container.
            cmd=['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=600m','--pids-limit=32','-v',f'{d}/sources.py:/scratch/sources.py:ro','-w','/scratch','python:3.12-slim-bookworm','python3','-B','-c','import json,sources; name,source,probes=next(iter(sources.bundles())); print(json.dumps({"source":source,"probes":list(probes)[:4]},allow_nan=False))']
            demo_res=subprocess.run(cmd,capture_output=True,timeout=40)
            more={}
            if demo_res.returncode==0 and len(demo_res.stdout)<25000:
                obj=json.loads(demo_res.stdout)
                more['FILE project/demo-source.json']=json.dumps(obj['source'],ensure_ascii=True,indent=2)+'\n'
                more['FILE project/demo-probes.json']=json.dumps(obj['probes'],ensure_ascii=True,indent=2)+'\n'
                demo='\n\nThe checkout includes `demo-source.json` and `demo-probes.json` for trying the public runtime locally.\n'
            final={'TICKET':ticket+demo+'\n','FILE project/runtime.py':parts['COMPANION'],'FILE project/README.md':info,**more,'FILE fixed/'+entry+'.py':parts['PROGRAM'],'FILE test/contract_copy.py':parts['COMPANION'],'FILE test/sources.py':fs['SCENARIOS'],'FILE test/scenarios.py':driver}
            out=target.with_suffix('.abi-new')
            out.write_text(serialized(final));out.replace(target)
            print(time.strftime('%H:%M:%S'),name,flush=True);return
        except Exception as exc:
            (d/f'error-{att}').write_text(traceback.format_exc()[-2000:])
            print('artifact retry',name,str(exc)[-140:],flush=True)
def main():
    lines=(ROOT/'artifact-briefs').read_text().splitlines()
    with F.ThreadPoolExecutor(max_workers=42) as p:list(p.map(generate,lines))
if __name__=='__main__':main()
