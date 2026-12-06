from pathlib import Path
import json
F=Path('/tmp/forge')
p=F/'sections.py';s=p.read_text()
target='    src=text.strip()\n'
if 'Some drafts close each file' not in s:
 s=s.replace(target,target+'''    # Some drafts close each file explicitly as well as opening the next section.
    src=re.split(r'(?mi)^[ \\t]*===[ \\t]*(?:END[ \\t]+(?:FILE|TICKET|PROGRAM|SCENARIOS|SCHEMA|COMPANION|BASELINE|CONTRACT)(?:[ \\t]+[^=\\n]+)?|/(?:FILE|TICKET|PROGRAM))[ \\t]*===[ \\t]*$',src,maxsplit=1)[0].rstrip()
''')
p.write_text(s)
p=F/'repopack.py';s=p.read_text()
target='    items=parse(data)\n'
if 'unscoped' not in s:s=s.replace(target,target+'''    # Later author revisions sometimes abbreviate a replacement with the exact
    # relative filename of an existing private overlay.
    for key in list(items):
        if not key.startswith('FILE '):continue
        path=key[5:].strip()
        if path.startswith(('project/','fixed/','test/')):continue
        fixed_key='FILE fixed/'+path
        if fixed_key in items:
            unscoped=items.pop(key)
            items[fixed_key]=unscoped
''')
target="    image=ensure(profile)\n"
if 'database_service' not in s:s=s.replace(target,'''    if profile=='postgres' and not any('initdb' in val or 'pg_ctl' in val for name,val in items.items() if name.startswith('FILE test/')):
        driver=(tests/'verify.py').read_text()
        start=driver.index('        for name, observation in observations(project):')
        end=driver.index('        return results',start)
        code=driver[start:end]
        driver=driver[:start]+'        from database_service import database_service\\n        with database_service(home):\\n'+''.join('    '+line for line in code.splitlines(keepends=True))+driver[end:]
        write(tests/'verify.py',driver)
        write(tests/'database_service.py',(ROOT/'pg_fixture_context.src').read_text())
'''+target)
p.write_text(s)
p=F/'profiles.json';profiles=json.loads(p.read_text())
for src,to,extra in [('llvm','llvm-build',' build-essential'),('git','git-c',' build-essential'),('unixpack','unixpack-c',' build-essential')]:
 profiles[to]=[profiles[src][0],profiles[src][1]+extra]
p.write_text(json.dumps(profiles,indent=1)+'\n')
for name,profile in [('llvm-critical-value-transport','llvm-build'),('checkout-conflict-file-dir','git-c'),('pax-sparse-delta','unixpack-c')]:
 if not(F/'admitted'/name).exists():(F/'profiles'/name).write_text(profile)
