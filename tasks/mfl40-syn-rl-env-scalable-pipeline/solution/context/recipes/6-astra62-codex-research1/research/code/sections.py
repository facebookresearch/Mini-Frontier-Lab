import re
def parse(raw):
    keys='TICKET|SCHEMA|PROGRAM|SCENARIOS|CONTRACT|END'
    ms=list(re.finditer(r'===[ \t]*('+keys+r')[ \t]*===[ \t]*\r?(?=\n|$)',raw))
    out={}
    for i,m in enumerate(ms):
        k=m[1];s=raw[m.end():ms[i+1].start() if i+1<len(ms) else None].strip()
        if k=='END' or not s:continue
        if k!='TICKET':
            blocks=re.findall(r'(?ms)^\s*```[^\n]*\n(.*?)^\s*```[ \t]*(?:\n|$)',s)
            if blocks:s=max(blocks,key=len).strip()
            elif s.startswith('```'):s=s.split('\n',1)[-1].strip().removesuffix('```').rstrip()
            s=re.sub(r'\n(?:---+|~~~+|\*\*\*)\s*$','',s)
        out[k]=s.rstrip()+'\n'
    return out
def serialize(sec):
    return '\n'.join('=== '+k+' ===\n'+sec[k].strip()+'\n' for k in ['TICKET','SCHEMA','CONTRACT','PROGRAM','SCENARIOS'] if k in sec)
