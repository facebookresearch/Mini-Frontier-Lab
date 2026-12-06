from pathlib import Path
import os,re

def texts(t,part,limit_each=38000):
    d=t/part
    if not d.is_dir():return ''
    out=[]
    for p in sorted(d.rglob('*')):
        if not p.is_file() or p.name in ('expected.json','expected.json.gz','objectives.json','test.sh','verify.py','support.py','contract_copy.py','fixture_writer.py','schema.sql') and part=='tests':continue
        try:
            data=p.read_bytes()
            if len(data)>200000 or b'\0' in data:continue
            s=data.decode()
        except UnicodeError:continue
        out.append('=== '+str(p.relative_to(t))+' ===\n'+s[:limit_each])
    return '\n\n'.join(out)
def public(t):
    return 'User ticket:\n'+(t/'instruction.md').read_text()+'\nStarting Dockerfile and public checkout:\n'+texts(t,'environment')
def materials(t):
    return public(t)+'\nReference files actually deployed:\n'+texts(t,'solution')+'\nPrivate input fixtures and consumers:\n'+texts(t,'tests')
