"""Inspection helpers for GNU ELF link policies; this program never executes the linked image."""
from pathlib import Path
import re,subprocess,os
def command(args,cwd):
    z=subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15,env={'PATH':'/usr/bin:/bin','LANG':'C','LC_ALL':'C'})
    if z.returncode:raise ValueError(str(args[:3])+' failed: '+z.stderr.decode(errors='replace')[:450])
    return z.stdout.decode()
def inspect_sections(w,names):
    hdr=command(['objdump','-h','image'],w);out={}
    for line in hdr.splitlines():
        m=re.match(r'^\s*\d+\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)',line)
        if m and m[1] in names:
            p=w/('bytes-'+str(len(out)));command(['objcopy','--dump-section',m[1]+'='+str(p),'image','/dev/null'],w)
            data=p.read_bytes()
            assert len(data)==int(m[2],16)
            out[m[1]]={'vma':int(m[3],16),'lma':int(m[4],16),'data':data.hex()}
    return out
def symbols(w,eligible):
    out={}
    for line in command(['nm','--defined-only','--format=posix','image'],w).splitlines():
        q=line.split()
        if len(q)>=3 and eligible(q[0]):out[q[0]]=int(q[2],16)
    return out
def main(fn):
    import sys,json
    with open(sys.argv[2]) as f:job=json.load(f)
    print(json.dumps(fn(sys.argv[1],job),indent=2,sort_keys=True))
