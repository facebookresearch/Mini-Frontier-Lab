import argparse,concurrent.futures as F,json,time
from api import ROOT,chat
from sections import parse
p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('kind',choices=['cli','repo']);p.add_argument('-j',type=int,default=32);a=p.parse_args()
repo=(ROOT/'repospec').read_text();cli=(ROOT/'cli_prompt').read_text()
pins=json.loads((ROOT/'pip_profiles.json').read_text())
def worker(line):
    if a.kind=='cli':
        slug,brief=line.split('|',1);pf='py';tasktype='cli_prompt';target=ROOT/'raw2'/(slug+'.txt')
        system=cli.split('=== SCENARIOS ===')[0].replace('following three body sections','following two body sections')+'\nOutput only these two sections. End immediately after the complete PROGRAM source. A separate pass will author fixtures. Give no sample outputs.'
    else:
        slug,pf,brief=line.split('|',2);tasktype='repospec';target=ROOT/'rawrepo'/(slug+'.txt')
        system=repo.split('=== FILE test/scenarios.py ===')[0]+'\nOutput only the ticket and project/fixed files, close with === END ===. An independent pass will write probes. No test sources in this response. Code should be compact and compile in the profile.'
        (ROOT/'profiles'/slug).write_text(pf)
    h=ROOT/'secondhalf'/(slug+'.txt')
    (ROOT/'ideas'/slug).write_text(brief);(ROOT/'queue'/slug).write_text(tasktype)
    if target.exists():return
    for i in range(3):
        try:
            if not h.exists():
                pk=json.loads((ROOT/'profiles.json').read_text()).get(pf,'')
                msg=f'Name {slug}. '+(f'Executable /usr/local/bin/{slug}. ' if a.kind=='cli' else 'Project root /work. ')+f'Available profile {pf}: {pk}, optional pinned Python packages {pins.get(pf,"none")}.\nTechnical brief: {brief}'
                txt,reason,usage=chat([dict(role='system',content=system),dict(role='user',content=msg)],'d',18000,0.56,True,budget=4000)
                sections=parse(txt)
                if reason!='stop' or 'TICKET' not in sections or (a.kind=='cli' and 'PROGRAM' not in sections) or (a.kind=='repo' and not any(k.startswith('FILE fixed/') for k in sections)):raise ValueError('incomplete first stage')
                h.write_text('\n'.join('=== '+k+' ===\n'+v for k,v in sections.items() if not k.startswith('FILE test/')))
            if a.kind=='cli':
                testsys='You receive an existing task contract and full implementation. Write ONLY a rigorous black-box case generator that exercises it across new valid inputs. Use the following case schema exactly. Never embed the expected result or use the candidate to generate cases. Give the actual header === SCENARIOS === followed by Python code, no other sections or fences.\n'+cli.split('=== SCENARIOS ===',1)[1].split('Use your thinking')[0]
            else:
                testsys="""Write independent black-box regression probes for an existing project and proposed general fix. 'project/' is the initial checkout, 'fixed/' supplies replacement files. Validate all ticket requirements across independent varied, seeded and distinguishing cases through the actual public API. Include regressions that demonstrably distinguish the existing and fixed implementation. Do not import or copy the corrected implementation into test fixtures. Use a single compile when possible. Use ONLY "from support import run" to invoke third party/candidate programs, no redefinition of run or test/support.py. No pytest or extra packages unless declared. Return just === FILE test/scenarios.py ===, defining observations(box) and yielding (name, actual_value) pairs not boolean pass/fail. Use any necessary additional === FILE test/client.c === etc. The probe reads such private source using Path(__file__).with_name('client.c') and copies into the disposable box before compiling. Clients should accept varied inputs, generate meaningful observational results, and avoid coupling to private methods. Do not read source/fixed files to judge behavior. Avoid assertions about program source, compilation warnings, whitespace unless normative, pointer addresses, unordered iteration, uninitialized padding, random ids or temporary paths. Replaying the suite twice MUST yield the same JSON-serializable results. No dependence on clock sleeps or runtime timing. Exactly this helper API is available: run(argv, *, cwd=None, input=b"", env=None, check=True, timeout=90)->subprocess.CompletedProcess with BYTES stdout/stderr. It runs as an ordinary user with box as default cwd. The first arg is a list, no implicit shell. Tests need at least 10 cases with multiple inputs and 3+ different actual outputs, exercising the full set of requested behaviors and combinations. End === END ===."""
            txt,reason,usage=chat([dict(role='system',content=testsys),dict(role='user',content=f'{slug}, profile {pf}, installed extras {pins.get(pf,"none")}.\n'+h.read_text())],'d',15500,0.46,True,budget=3500)
            se=parse(txt);want='SCENARIOS' if a.kind=='cli' else 'FILE test/scenarios.py'
            if reason!='stop' or want not in se:raise ValueError('incomplete fixture stage')
            tmp=target.with_suffix('.writing');tmp.write_text(h.read_text()+'\n'+'\n'.join('=== '+k+' ===\n'+v for k,v in se.items() if k==want or (a.kind=='repo' and k.startswith('FILE test/'))));tmp.replace(target)
            print(time.strftime('%H:%M:%S'),slug,flush=True);return
        except Exception as e:print('retry',slug,str(e)[-150:],flush=True)
with F.ThreadPoolExecutor(max_workers=a.j) as pool:list(pool.map(worker,[l for l in (ROOT/a.file).read_text().splitlines() if l and not l.startswith('#')]))
