"""One deliverable per model call; authoritative docstring, executable semantics, independent code and fixtures."""
from api import ROOT as R, chat
from two import filebody
from sections import parse,serialize
import ast,re,threading,time,sys,concurrent.futures as F,random,traceback,json
DS=R/'singles';DS.mkdir(exist_ok=True)
def only_code(prompt,user,engine,thinking,limit=15000,t=.45):
    body,stop,u,reason=chat([dict(role='system',content=prompt),dict(role='user',content=user)],engine,limit,t,thinking,budget=0)
    code=filebody(body)
    if stop=='length' or len(code)<150:raise ValueError('length/short '+str((stop,len(code),u.get('completion_tokens'))))
    return code
def single(item):
    s,m,idea=item;p=R/'raw'/(s+'.txt');d=DS/s;d.mkdir(exist_ok=True)
    if p.exists():return
    (R/'ideas'/s).write_text(m+'|'+idea)
    instructions=(R/(m+'.prompt')).read_text();parts=parse(instructions);ctx=instructions.split('Return')[0]
    spec_file=d/'model.py';ticket_file=d/'ticket.md';ddlfile=d/'schema.sql'
    if m in ('sql','trigger'):schema='\nAlso define a constant SCHEMA, a literal triple-quoted string containing this SQLite DDL: '+parts['SCHEMA']
    else:schema=''
    if not spec_file.exists():
        for retry in range(3):
            try:
                e='q' if not (R/'ctl'/'single-ds').exists() else 'd'
                sysm="""Author the canonical public Python model for one original Linux engineering task. Final answer: ONE complete Python 3.12 module, without any other file or surrounding commentary. Start with a module-level docstring written as the domain specification for an engineer. Explain the practical goal, representations/units, input promises/bounds, outputs and substantial semantics of this particular project. Keep this public API and documentation consistent, with clean conceptual rules. Avoid duplicating intricate pseudocode in prose when readable functions specify it exactly. It is the ONLY behavioral contract. Do not include a solution to the target task, test data, test harness commentary or implementation hints. Do not invent deployment paths, CLI, libraries or example outputs. Python standard library only, no floats in JSON exchanges, string keys and real lists, values deterministic and input-driven. No exploitation or bio/weapon topics. The implementation should be useful and complete; don't oversimplify the engineering mechanism."""
                user='Project: '+s+'\nArea: '+idea+'\nType of engineering project:\n'+ctx+'\n\nImplement EXACTLY this public specification API in your module (also a module docstring as requested):\n'+parts['CONTRACT']+schema
                code=only_code(sysm,user,e,False,10500,.56+.05*retry)
                tree=ast.parse(code);doc=ast.get_docstring(tree) or ''
                if len(doc)<150:raise ValueError('missing public description')
                if m in ('sql','trigger'):
                    ddl_node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(getattr(t,'id','')=='SCHEMA' for t in n.targets))
                    ddl=ast.literal_eval(ddl_node.value);assert isinstance(ddl,str) and 'create table' in ddl.lower()
                    ddlfile.write_text(ddl)
                ticket_file.write_text(doc);spec_file.write_text(code)
                print('MODEL',s,e,len(code),flush=True);break
            except Exception as ex:print('MODELERR',s,repr(ex)[:140],flush=True)
        else:return
    code=spec_file.read_text()
    public='PROJECT '+s+'\nNormative public specification:\n'+code
    # Ready inputs for independent consumers; highest priority is reference, then varied valid cases.
    def fixtures():
        if (d/'fixtures.py').exists():return
        for retry in range(2):
            e='q' if not (R/'ctl'/'single-ds').exists() else 'd'
            try:
                f=only_code('You are writing a single Python module to generate meaningful valid fixtures for a software engineering project. Return only the complete source. No demonstration or external packages. Use local random.Random(seed). Cover real interlocking edge cases and vary across seeds. Do not calculate expected answers or include target solutions.',public+'\nRequired fixture module API:\n'+parts['SCENARIOS'],e,False,10000,.52+retry*.08)
                compile(f,'fixtures.py','exec');assert 'def cases(' in f
                (d/'fixtures.py').write_text(f);return
            except Exception as ex:print('CASEERR',s,repr(ex)[:140],flush=True)
    def implement():
        if (d/'impl').exists():return
        for retry in range(2):
            try:
                q='Please implement this engineering artifact. Return only the full implementation file. Think through correctness including challenging valid cases. '
                if m in ('perf','inverse','synth'):q+='Use Python standard library, no main or CLI.'
                body=only_code(q,public+'\n\nNeeded implementation/API:\n'+parts['PROGRAM'],'d',True,21000,.34+retry*.08)
                if m in ('perf','inverse','synth'):compile(body,'impl.py','exec')
                (d/'impl').write_text(body);return
            except Exception as ex:print('IMPLERR',s,repr(ex)[:150],flush=True)
    # Outputs independent given the public file.
    with F.ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda f:f(),[fixtures,implement]))
    if not (d/'fixtures.py').exists() or not (d/'impl').exists():return
    sec=dict(CONTRACT=code,TICKET=ticket_file.read_text(),PROGRAM=(d/'impl').read_text(),SCENARIOS=(d/'fixtures.py').read_text())
    if schema:sec['SCHEMA']=ddlfile.read_text()
    tmp=p.with_suffix('.single');tmp.write_text(serialize(sec));tmp.replace(p);print('DONE',s,m,flush=True)
if __name__=='__main__':
    items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as x:list(x.map(single,items))
