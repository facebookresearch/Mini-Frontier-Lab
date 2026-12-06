from pack import *
from flowlang import unpack
from ircompiler import sql,jq
from xbackend import stylesheet
from irwork import IRSQL,IRJQ
from packx import FOOT
from single import only_code
from live import js
from cleanfiles import python
import random
FLOWFOOT={'flowxml':FOOT['xslt'],'flowsql':IRSQL,'flowjq':IRJQ}
def buildflow(s,m,code):
    return build_policy(s,m,code,*unpack(code))
def build_policy(s,m,code,doc,pub,comp,fixtures,override=None,paired=False):
    st=R/'flow/stage'/s;st.mkdir(exist_ok=True)
    prog={'flowxml':stylesheet,'flowsql':sql,'flowjq':jq}[m](comp)
    if m=='flowxml':
        pub+='\n'+(R/'xml_bridge.py').read_text().replace("o['attrs'].items()","o.get('attrs',{}).items()").replace("str(o['text'])","str(o.get('text',''))").replace("in o['children']","in o.get('children',[])")
    wr(st/'model.py',pub);wr(st/'fixtures.py',fixtures);wr(st/'program',prog);shutil.copy(R/'ircheck.py',st/'ircheck.py')
    shutil.copy(R/'flow_capture.py',st/'capture.py');shutil.copy(R/'xml_checker.py',st/'checker.py')
    base={'flowxml':'forge-local-xslt','flowjq':'forge-local-jq','flowsql':BASE}[m]
    res=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1600m','--pids-limit=48','--tmpfs','/tmp:rw,size=64m','-e','METHOD='+m,'-e','PAIRED='+str(int(paired)),'-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-v',str(st)+':/src:ro',base,'python3','/src/capture.py'],timeout=130,capture_output=True)
    if res.returncode:raise ValueError(res.stderr.decode(errors='replace')[-2100:])
    cap=json.loads(res.stdout);sample=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';env=t/'environment';pu=env/'work';te=t/'tests'
        for dst in [pu/'model.py',te/'model.py']:wr(dst,pub)
        if m=='flowxml':
            # The acceptance fixtures supply XML strings even when the source used a compact record builder.
            if not paired:fixtures=fixtures.replace('def cases(','def source_cases(',1)+'\nfrom model import xml_text\ndef cases(seed):\n    for item in source_cases(seed):\n        yield item if isinstance(item,str) else xml_text(item)\n'
            wr(pu/'example.xml',sample[0]);wr(pu/'example-result.xml',sample[1]);path='/work/migrate.xsl'
            shutil.copy(R/'xml_checker.py',te/'checker.py')
            verify="""import checker, fixtures, model
impl=checker.load_impl('/work/migrate.xsl')
for i,d in enumerate(fixtures.cases(714392)):
    got,want,_=checker.comparison(impl,d,model)
    if got!=want:raise ValueError(f'document {i} migration differs')
"""
        else:
            for val,name in zip(sample,['example.json','example-result.json']):wr(pu/name,json.dumps(val,ensure_ascii=False,indent=2)+'\n')
            path='/work/report.sql' if m=='flowsql' else '/work/filter.jq'
            if m=='flowsql':wr(pu/'schema.sql','CREATE TABLE requests(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);\n')
            shutil.copy(R/'ircheck.py',te/'ircheck.py')
            verify="from ircheck import exercise\nimport model,fixtures\nexercise("+repr('irsql' if m=='flowsql' else 'irjq')+","+repr(path)+",list(fixtures.cases(714392)),model)\n"
        wr(te/'fixtures.py',fixtures);wr(te/'test.sh',TEST,0o755);wr(te/'verify.py',verify)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > "+path+" <<'FORGE_CODE_EOF'\n"+prog.rstrip()+"\nFORGE_CODE_EOF\n",0o755)
        if m=='flowxml':
            from compactxml import compact
            wr(t/'solution/solve.sh',override if override is not None else compact(),0o755)
        docker='FROM '+BASE+'\n' if m=='flowsql' else (R/'images'/('jq' if m=='flowjq' else 'xslt')/'Dockerfile').read_text()
        wr(env/'Dockerfile',docker+'WORKDIR /work\nCOPY work/ /work/\n');wr(t/'task.toml',TOML)
        wr(t/'instruction.md',doc.strip()+'\n\n'+FLOWFOOT[m]+'\n')
        size=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if size>4550000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method=m,ir_size=len(comp.i),size=size,rawhash=h(code));js(R/'meta'/(s+'.json'),cap);return cap
def gen(it):
    s,m,brief=it;p=R/'flow/raw'/(s+'.py');d=R/'flow/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text(m+'|'+brief);issue=''
    for a in range(4):
        try:
            if not a and p.exists():c=p.read_text()
            else:
                prompt=(R/'flow_prompt').read_text()+('\n'+(R/'flow_xml_prompt').read_text() if m=='flowxml' else '')
                user='Write one complete source module now, with module docstring, FLOW as one literal list of statement lists, and def cases(seed).\nProject: '+s+'\nDomain: '+brief
                if p.exists():user+='\nThe previous module failed, revise it preserving the problem and diverse valid coverage.\n'+p.read_text()+'\nDiagnostic (unsupported operator must be expressed using the listed operations):\n'+issue
                c=python(only_code(prompt,user,'d',False,14000,.52 if not a else .32),'cases');compile(c,s,'exec');p.write_text(c)
            cap=buildflow(s,m,c);print('FLOW',s,cap,flush=True);return
        except Exception as e:issue=traceback.format_exc()[-2400:];wr(d/f'try{a}',issue);print('FLOWERR',s,a,repr(e)[:155],flush=True)
if __name__=='__main__':
    seen=set();ex=F.ThreadPoolExecutor(int(sys.argv[2]))
    while True:
        items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
        for it in items:
            if it[0] not in seen:seen.add(it[0]);ex.submit(gen,it)
        if (R/'ctl'/'stop-flow-gen').exists():break
        time.sleep(2)
    ex.shutdown()
