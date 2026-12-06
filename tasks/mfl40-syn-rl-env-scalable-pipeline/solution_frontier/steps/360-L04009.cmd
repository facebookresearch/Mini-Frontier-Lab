cat > /tmp/lab/prompts/increment <<'EOF'
You maintain an existing benign standalone Linux data utility. Produce an original, substantial *maintenance release* extending its actual domain capabilities. Existing source will stay unmodified and your top-level additions are inserted immediately before its final __main__ dispatch. Engineer two interdependent new subcommands with task-specific names: one makes a useful domain artifact using the existing input grammar or data model; another consumes that artifact together with original records to carry out a nontrivial reconciliation, transformation, interpretation or recovery. Pick the right coupled operations for this actual software. Avoid generic validation, trivial wrappers, superficial output formatting, arbitrary puzzles, extra unrelated operations and shell scripts. Implement new algorithms (e.g. domain-specific interval/boundary resolution, multidimensional consistency, cache+revision semantics, exact binary transformations, transactional merge precedence); incorporate real old helpers/format where appropriate. The feature itself should need several dependent stages and be useful to a practitioner even when the old application is already correct. Existing commands and file formats are unchanged.
Use deterministic Python 3.12 stdlib only. Entirely offline, ordinary local input/output files under working directory, UTC / fixed explicit times. No devices, subprocess, native-library loading, introspection, dynamic source, networking, credentials, external commands, attacks, vulnerabilities or harmful topics. No artificial time requirements. Keep ordinary inputs and outputs small. Build clean robust parsing and unambiguous deterministic ties and defaults. If JSON printing, finite only. Write idiomatic Python, about 120-280 substantive lines across 5-12 named helper functions for the new behavior. Prefix names of *your own new helpers* with ux_ to avoid conflicts. Reuse suitable existing domain helpers by their actual names; do not overwrite them. Your new dispatcher receives the full list of user arguments starting with the subcommand, uses cwd and stdin as needed, writes output/updates disk, and returns an integer exit code. No top-level execution, no sys.exit for successful paths, no main guard. No annotations requiring types unavailable at import time.
Output ONLY two sections in order:
=== OVERVIEW ===
A precise release note / field manual in Markdown for the new commands: real CLI syntax for every operand, input document/file records and units, output paths and schema, main domain transitions/defaults/boundaries/ties/errors actually implemented. 300–650 words. Start with a suitable domain-specific engineering title. No hidden tests, no benchmark framing, no mention of code generation.
=== PROGRAM ===
Python source that can be appended to the provided legacy module. Must define UPGRADE_COMMANDS = ('new-command-a','new-command-b') with the real literal names, and def upgrade_main(argv). Everything needed for your feature goes in this section. No other sections or prose.
EOF
cat > /tmp/lab/prompts/increment-cases <<'EOF'
Write an independent functional field corpus for the two new commands of a deterministic benign local utility. Output only self-contained Python 3.12 stdlib code defining cases() yielding 15–24 dictionaries: {name:str,files:{relative_path:str_or_bytes},steps:[{args:[str,...],stdin:optional str_or_bytes}, ...]}. Focus entirely on legal, meaningful normal transactions of the newly released commands; include all required CLI operands and file content constraints. At least 12 transactions must actually succeed with different semantic outputs. At least 7 workflows should call both new commands in succession and consume the actual artifact produced by the first command. Where useful also call existing subcommands in the same working directory. Exercise stateful combinations of deep code branches, exact ties and interactions between stages. The corpus must not depend on the implementation being importable: construct input records and any initial files independently. No expected outputs, no scaffolding files made of implementation code, no shell or interpreter commands, no network, symlinks, privileges, current time or huge workloads. Avoid repeated no-ops and cases where missing inputs only trigger errors. If complex binary file construction is needed, build it with its actual legal record structure and checksums. Use helpers and comprehensible fixtures.
EOF
cat > /tmp/lab/repo_author.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,sys,json,random,re,ast,traceback
from pack import R,write,sections
from sample import read
from api import chat
from modwrite import code
from archive_lane import BLOCK
from author import deny
D=R/'repo-drafts';D.mkdir(exist_ok=True)
def base_program(p):
 return (p/'solution/portable.py').read_text()
def split(src):
 t=ast.parse(src);v=t.body[-1];assert isinstance(v,ast.If) and '__name__' in ast.unparse(v.test) and '__main__' in ast.unparse(v.test),'needs conventional final main guard'
 ln=src.splitlines(keepends=True);return ''.join(ln[:v.lineno-1]),'\n'.join(ast.unparse(i) for i in v.body)
def author(p,w):
 n=p.name;src=base_program(p);split(src);st=read(R/'stats'/(n+'.json'));orig=st.get('core',n)
 old=(p/'environment/work/FIELD_GUIDE.md').read_text() if (p/'environment/work/FIELD_GUIDE.md').is_file() else (p/'instruction.md').read_text()
 try:
  body,finish,*_=chat([dict(role='system',content=(R/'prompts/increment').read_text()),dict(role='user',content='Technical application: '+orig+'\nExisting release source:\n'+src+'\nExisting usage context:\n'+old[:4800])],'d',15000,.55,True,budget=2400)
  assert finish=='stop';s=sections(body);ext=code(s['PROGRAM'],'upgrade_main');guide=s['OVERVIEW'];assert ext and len(ext)>2600 and len(guide)>700 and not BLOCK.search(ext)
  tree=ast.parse(ext);cmd=next(ast.literal_eval(i.value) for i in tree.body if isinstance(i,ast.Assign) and any(isinstance(a,ast.Name) and a.id=='UPGRADE_COMMANDS' for a in i.targets))
  assert 2<=len(cmd)<=4 and all(re.fullmatch(r'[a-z][a-z0-9-]{1,32}',a) for a in cmd);assert len({i.name for i in tree.body if isinstance(i,ast.FunctionDef)})>=4
  w.mkdir(exist_ok=True);write(w/'increment.py',ext);write(w/'release.md',guide);write(w/'commands.json',json.dumps(cmd));write(w/'source.json',json.dumps(dict(parent=n,core=orig)))
  print(time.strftime('%H:%M:%S'),'new release code',n,len(ext),cmd,flush=True)
 except Exception as e:write(w/'author.error',repr(e));print('release author issue',n,str(e)[:90],flush=True)
def cases(p,w):
 try:
  msg='Old code:\n'+base_program(p)+'\nNew code:\n'+(w/'increment.py').read_text()+'\nRelease notes for corroboration:\n'+(w/'release.md').read_text()+'\nPreviously accepted old inputs for format context:\n'+(p/'tests/cases.py').read_text()[:7500]
  text,reason,*_=chat([dict(role='system',content=(R/'prompts/increment-cases').read_text()),dict(role='user',content=msg)],'d',11000,.47,False)
  sc=code(text,'cases');assert sc and len(sc)>1100;write(w/'cases.py',sc);print(time.strftime('%H:%M:%S'),'new release corpus',p.name,len(sc),flush=True)
 except Exception as e:write(w/'cases.error',repr(e))
def main():
 seen=set();cs=set();pend={};jobs={};rng=random.Random(836)
 with ThreadPoolExecutor(34) as au,ThreadPoolExecutor(24) as ca:
  while not (R/'REPOAUTHOR_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()};jobs={n:f for n,f in jobs.items() if not f.done()};opts=[];xx=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);n=f.stem
    if st.get('fam')!='archive':continue
    p=R/'cand'/n;w=D/n
    if not p.is_dir() or deny.search(n):continue
    if (w/'increment.py').is_file():
     if n not in cs and not (w/'cases.py').is_file():xx.append((rng.random(),n,p,w))
     continue
    if n in seen or (w/'author.error').exists():continue
    try:src=base_program(p);split(src)
    except:continue
    if len(src)>42000 or len(src)<2500 or BLOCK.search(src):continue
    v=rng.random()+.6*(not (Path('/app/output/tasks')/n).is_dir())+.2*st.get('archive_docs',False)
    opts.append((v,n,p,w))
   for _,n,p,w in sorted(opts,reverse=True)[:max(0,min(34-len(pend),165-len(seen)))]:w.mkdir(exist_ok=True);seen.add(n);pend[n]=au.submit(author,p,w)
   for _,n,p,w in sorted(xx,reverse=True)[:max(0,24-len(jobs))]:cs.add(n);jobs[n]=ca.submit(cases,p,w)
   time.sleep(4)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u repo_author.py > logs/repo-author 2>&1