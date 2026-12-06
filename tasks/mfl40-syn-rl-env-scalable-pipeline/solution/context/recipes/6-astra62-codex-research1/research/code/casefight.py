from packx import *
from single import only_code
from live import read,js,digest,method
from sections import serialize
from audit import footer
def getsec(s):
    p=R/'candidates'/s;m=method(s)
    sec=dict(CONTRACT=(p/'environment/work/model.py').read_text(),SCENARIOS=(p/'tests/fixtures.py').read_text(),
             TICKET=(p/'instruction.md').read_text().split(footer(m,s),1)[0].strip())
    st=(p/'solution/solve.sh').read_text();sec['PROGRAM']=st.split("<<'FORGE_CODE_EOF'\n",1)[1].split('\nFORGE_CODE_EOF\n',1)[0]+'\n'
    if (p/'environment/work/schema.sql').exists():sec['SCHEMA']=(p/'environment/work/schema.sql').read_text()
    return sec
def run_probe(src,code,guardfile=None,sec=None):
    s=src.name;m=method(s);sec=sec or getsec(s)
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        w=Path(tmp);wr(w/'model.py',sec['CONTRACT']);wr(w/'probes.py',code);wr(w/'answer.py' if m in ('synth','inverse','perf') else w/'program',sec['PROGRAM'])
        if 'SCHEMA' in sec:wr(w/'schema.sql',sec['SCHEMA'])
        if (src/'tests/checker.py').is_file():shutil.copy(src/'tests/checker.py',w/'checker.py')
        shutil.copy(R/'checklib.py',w/'checklib.py');shutil.copy(R/'challenge_run.py',w/'run.py')
        if guardfile and guardfile.is_file():shutil.copy(guardfile,w/'guard.py')
        base='forge-local-'+m if m in ('jq','xslt') else BASE
        cmd=['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1300m','--pids-limit=48','--tmpfs','/tmp:rw,size=80m','-e','METHOD='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w)+':/src:ro',base,'python3','/src/run.py']
        try:p=subprocess.run(cmd,capture_output=True,timeout=45)
        except subprocess.TimeoutExpired:return {'error':'challenge execution timeout (unknown cause)'}
        if p.returncode:return {'error':p.stderr.decode(errors='replace')[-850:]}
        try:return {'results':json.loads(p.stdout)}
        except:return {'error':'invalid tester transcript'}
def fight(src,issues,where,guardfile):
    s=src.name;m=method(s);file=where/'probes.py'
    sec=getsec(s)
    try:
        if not file.exists():
            sy="""Your job is to try to reproduce alleged conformance problems in the engineer's actual code with concrete SMALL VALID test inputs. Return only a complete Python 3.12 module defining probes(), yielding 3 to 10 diverse inputs within the exact public domain, stressing each material alleged defect and interacting branches. You may import public module model, no other project modules. No assertions about expected output; our runner checks each actual implementation. Do not import the solution or copy tests. Prefer minimal reproductions. Keep sizes tiny even for performance tasks, no intentionally malformed inputs. If a critic's claim is mathematically mistaken, a concrete valid discriminating example is especially useful. If only a prose promise is disputed, test its boundary. Use simple deterministic code, Python standard library only. Return the module, no explanation."""
            shape={'sql':'a dict of table_name -> list of rows in DDL order, missing tables are empty','inverse':'a pair (context, valid_source), not an observation. The runner encodes it.','perf':'a small valid JSON workload where both legacy and fast algorithms finish quickly','trigger':'a valid sequence of event rows in DDL order','synth':'a valid JSON source object feasible in the deployment profile','xslt':'a valid input XML string','jq':'a valid input JSON value'}[m]
            msg='Yield '+shape+' for each probe.\nPUBLIC ISSUE:\n'+(src/'instruction.md').read_text()+'\nPUBLIC MODEL:\n'+sec['CONTRACT']+'\nSCHEMA:\n'+sec.get('SCHEMA','')+'\nCODE UNDER TEST:\n'+sec['PROGRAM']+'\nDISPUTED CLAIMS:\n'+issues
            code=only_code(sy,msg,'d',False,4500,.31);compile(code,'probes.py','exec');file.write_text(code)
        return run_probe(src,file.read_text(),guardfile)
    except Exception as e:return {'error':'probe preparation: '+repr(e)[:500]}
