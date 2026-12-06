"""First define public semantics & inputs; an independent author implements only from public semantics."""
import json,re,time,sys,random,traceback,concurrent.futures as F,os
from pathlib import Path
from structured import call
from sections import serialize,parse
from api import ROOT as R,chat
D=R/'split';D.mkdir(exist_ok=True)
def filebody(s):
    b=re.findall(r'(?ms)^[ \t]*```[^\n]*\n(.*?)^[ \t]*```[ \t]*(?=\n|$)',s)
    if b:return max(b,key=len).strip()+'\n'
    if '=== PROGRAM ===' in s:return parse(s).get('PROGRAM','')
    return s.strip()+'\n'
def split(it):
    slug,m,brief=it;raw=R/'raw'/(slug+'.txt')
    if raw.exists():return
    d=D/slug;d.mkdir(exist_ok=True);(R/'ideas'/slug).write_text(m+'|'+brief)
    prompt=(R/(m+'.prompt')).read_text()
    head=prompt.split('Return')[0]
    sec=parse(prompt)
    # Explicit two-stage workflow. No target implementation requested in the first call.
    keys=['TICKET']+(['SCHEMA'] if m in ('sql','trigger') else [])+['CONTRACT','SCENARIOS']
    sys1="""Design the public specification and input fixtures of ONE original technically difficult Linux software/data engineering project. An independent implementer will solve it from that specification. Produce runnable finished modules, not a proposal. Build a real coherent mechanism with a substantial algorithmic hurdle; keep semantics clean and fully specified. No exploits/attacks, weapons or biology. Python 3.12 standard library. Provide literal full contents of the required fields in a JSON object, no ellipses, placeholders, prose about writing the files, markdown fences or links to hidden data. Fields:
TICKET: Domain-specific part of a professional ticket: what to build, field names, exact input guarantees and bounds that matter. Cross-reference /work/model.py as normative. Do NOT invent CLI paths or names; exact invocation, acceptance, and examples are added by packaging.
"""+head+'\n'+'\n'.join(k+': '+sec.get(k,'') for k in keys if k!='TICKET')
    sp=d/'spec.json'
    if sp.exists(): parts=json.loads(sp.read_text())
    else:
        for ix in range(3):
            try:
                parts,u=call([dict(role='system',content=sys1),dict(role='user',content=f'Author this project now, with COMPLETE public semantics and diverse generator code.\nProject: {slug}\nBrief (adapt for feasibility, preserving technical core): {brief}')],keys,limit=11000,budget=0,temp=.64+ix*.07)
                if any(len(parts[k].strip())<(100 if k!='SCHEMA' else 40) for k in keys):raise ValueError('incomplete file')
                compile(parts['CONTRACT'],slug,'exec');compile(parts['SCENARIOS'],'fixtures','exec')
                sp.write_text(json.dumps(parts));print('SPEC',slug,u.get('completion_tokens'),flush=True);break
            except Exception as e:print('SPECFAIL',slug,repr(e)[:150],flush=True)
        else:return
    sy2="""You are maintaining a software component. Implement it carefully. The supplied Python model is authoritative. Return ONE complete implementation file, no commentary. It must work on all inputs meeting the public contract, not just examples. Use comments for essential invariants. You may use a markdown fence around the file. Do not include test cases, stubs or a demonstration. For Python use only the standard library and no top-level I/O. For SQL write a valid SQLite 3.40.1 installation script. For XSLT use only libxslt XSLT 1.0 + EXSLT without external resources. For jq deployment use jq 1.6."""
    task='REQUESTED IMPLEMENTATION:\n'+sec['PROGRAM']+'\n\nDOMAIN TICKET:\n'+parts['TICKET']+'\n\nPUBLIC MODEL:\n'+parts['CONTRACT']+('\n\nDDL:\n'+parts['SCHEMA'] if 'SCHEMA' in parts else '')
    for ix in range(2):
        try:
            body,stop,u,reason=chat([dict(role='system',content=sy2),dict(role='user',content=task)],'d',16000,.35+.15*ix,True,budget=0)
            code=filebody(body)
            if stop=='length' or len(code)<100:raise ValueError('incomplete implementation')
            if m in ('perf','synth','inverse'):compile(code,'impl.py','exec')
            parts['PROGRAM']=code;q=raw.with_suffix('.split');q.write_text(serialize(parts));q.replace(raw)
            print('PUB_IMPL',slug,m,u.get('completion_tokens'),flush=True);return
        except Exception as e:print('IMPLFAIL',slug,repr(e)[:160],flush=True)
def main():
    rr=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(split,rr))
if __name__=='__main__':main()
