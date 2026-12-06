import concurrent.futures as F
import json,os,shutil,subprocess,sys,time,traceback
from api import ROOT,chat
from refine import serialized
from sections import parse
from base import ensure
from pathlib import Path

STAGE=ROOT/'native-work'
STAGE.mkdir(exist_ok=True)
BRIEFS=[line.split('|',2) for line in (ROOT/'native-briefs').read_text().splitlines() if line]

def make(line):
    slug,profile,brief=line
    job=STAGE/slug
    job.mkdir(exist_ok=True)
    raw=ROOT/'rawrepo'/(slug+'.txt')
    (ROOT/'queue'/slug).write_text('repospec')
    (ROOT/'profiles'/slug).write_text(profile)
    (ROOT/'ideas'/slug).write_text(brief)
    try:
        build=ensure(profile)
        technology=json.loads((ROOT/'profiles.json').read_text())[profile]
        pinned=json.loads((ROOT/'pip_profiles.json').read_text()).get(profile,'stdlib only')
        options=f'Native image {technology}. Fixed Python extras {pinned}. All processes run unprivileged without an external network. Native tools in this installed environment work normally.'
        author=(ROOT/'repospec').read_text().split('=== FILE test/scenarios.py ===')[0]
        author+="""\nReturn ONLY TICKET and FILE project/... and FILE fixed/... (replacement) sections. Give the complete checkout and reference, built around the real runtime specified. An independent developer will implement private tests relying solely on the public ticket and project. The starting source and any public runtime/evaluator should precisely establish all contracts, schemas, type/language support, errors, normal CLI and file layout. Existing producers or reference data may be normative at specific paths, but may not implement the requested operation. Use an ordinary business bug or capability request which requires substantive design or algorithmic repair. Limit scope when needed; do not fake external technology or merely repair authors' tests. Put actual compilable files at named paths. Necessary integration/build commands must work in arbitrary writable checkouts. No 'test harness' prose in public ticket. The tests run external programs, comparing semantic evidence rather than unstable native IDs or timestamps. All Python dependency declarations, including build dependencies, pinned exactly. Do not require technologies absent from profile. End with === END ===. No private tests in this response."""
        issue=f'{slug}. {options}\nUser domain objective: {brief}'
        for i in range(3):
            if (job/'author.txt').exists():break
            text,stop,u=chat([dict(role='system',content=author),dict(role='user',content=issue)],'d',20800,.53,True,budget=3600)
            (job/f'draft-{i}').write_text(text)
            body=parse(text)
            if stop=='stop' and 'TICKET' in body and any(k.startswith('FILE project/') for k in body) and any(k.startswith('FILE fixed/') for k in body):
                (job/'author.txt').write_text(serialized({k:v for k,v in body.items() if not k.startswith('FILE test/')}))
        src=parse((job/'author.txt').read_text())
        consumer=serialized({k:v for k,v in src.items() if k=='TICKET' or k.startswith('FILE project/')})
        tester=(ROOT/'repospec').read_text().split('=== FILE test/scenarios.py ===',1)[1]
        syst="""Write only private consumer fixtures for the supplied public engineering ticket and buggy starting checkout. Do not solve or copy the candidate implementation. The starting code is intentionally incorrect. Exercise ordinary public behavior through actual native tools and independent domain inputs, checking different input properties including fragmentation, cycles, transitions or inheritance where relevant. Check general solutions, never private code shape or exact bytes with multiple valid encodings. Measure real state/outputs. Use at least 10 meaningful crafted and seeded regression observations with several distinct returned values, and explicitly test the subtle public boundary cases. Use separate jobs/temporary paths when necessary. A build+consumer under the intended normal installed runtime must work as an ordinary user. Prefer actual native producers or consumers of artifacts as independent ground truth. Where multiple semantic answers are legal, validate the stated invariants in the private consumer and yield an input-derived normalized observation independent of which legal representation was chosen. After a real semantic comparison, return meaningful public observations, not lists of generic PASS strings or test counts. No assertions about hidden helper names, source or code style. A candidate gets only the work tree.\nOutput literal === FILE test/scenarios.py ===, defining observations(box) and any additional === FILE test/your_client.ext === followed by complete contents. Inside observations(box), box contains precisely the contents of project/, already overlaid with the candidate changes. Additional private client files are siblings of /tests/scenarios.py; read them in Python with Path(__file__).with_name(...) then write into box before compiling. Never access a project/ or fixed/ subdir unless it exists in the public checkout. Use from support import run and its exact interface. Never use arbitrary code read from output. """+tester
        for i in range(3):
            if raw.exists():break
            res,stop,u=chat([dict(role='system',content=syst),dict(role='user',content=options+'\nPublic checkout:\n'+consumer)],'d',15500,.43,True,budget=2700)
            (job/f'fixtures-{i}').write_text(res)
            ts={k:v for k,v in parse(res).items() if k.startswith('FILE test/')}
            if stop!='stop' or 'FILE test/scenarios.py' not in ts:continue
            try:compile(ts['FILE test/scenarios.py'],'scenarios','exec')
            except SyntaxError:continue
            temp=raw.with_suffix('.native-new');temp.write_text(serialized({**src,**ts}));temp.replace(raw)
        if not raw.exists():raise ValueError('fixture response never completed')
        cap=subprocess.run([sys.executable,str(ROOT/'build_one.py'),'repospec',slug,str(raw),str(job/'packed'),str(job/'work')],capture_output=True,timeout=450)
        if not cap.returncode:
            dest=ROOT/'candidates'/slug
            if not dest.exists():os.rename(job/'packed'/slug,dest)
            print(time.strftime('%H:%M:%S'),'native capture',slug,flush=True)
        else:
            diag=(cap.stdout+cap.stderr).decode(errors='replace')[-4300:];(job/'capture.error').write_text(diag)
            f=ROOT/'progress'/(slug+'.error')
            if not f.exists() or 'KeyError: '+repr(profile) in f.read_text():f.write_text(diag)
            print(time.strftime('%H:%M:%S'),'native needs repair',slug,flush=True)
    except Exception:
        (job/'error').write_text(traceback.format_exc()[-1600:]);print('native error',slug,flush=True)

with F.ThreadPoolExecutor(max_workers=20) as p:list(p.map(make,BRIEFS))
