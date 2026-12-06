import re
def body(text):
    src=text.strip()
    # Model output may use a Markdown horizontal rule between sections.
    src=re.sub(r'(?:\n[ \t]*---[ \t]*)+\Z','',src).rstrip()
    if src.startswith('```') or src.startswith('~~~'):
        fence=src[:3]
        lines=src.splitlines()
        indices=[i for i in range(1,len(lines)) if lines[i].strip()==fence]
        if indices:
            stop=indices[-1]
            while stop>1 and lines[stop-1].strip()==fence:stop-=1
            src='\n'.join(lines[1:stop])
        else:src='\n'.join(lines[1:])
    return src.strip('\n')+'\n'
def parse(raw,first=None):
    normalized=re.sub(r"^[ \t]*\#{1,3}[ \t]+(PROGRAM|SCENARIOS|TICKET|SCHEMA)[ \t]*$",r"=== \1 ===",raw,flags=re.M)
    pattern=r"===[ \t]*(TICKET|SCHEMA|PROGRAM|SCENARIOS|BASELINE|COMPANION|CONTRACT|FILE [^\n=]+?|END)[ \t]*===[ \t]*\r?(?=\n|$)"
    matches=list(re.finditer(pattern,normalized))
    out={}
    for i,m in enumerate(matches):
        k=m[1].strip()
        if k=='END':continue
        s=body(normalized[m.end():matches[i+1].start() if i+1<len(matches) else len(normalized)])
        if s.strip() and s.strip() not in ('KEEP','UNCHANGED','(unchanged)'):out[k]=s
    if first and first not in out and matches:
        # the first section sometimes arrives as a fenced block without its marker (after spilled reasoning)
        pre=normalized[:matches[0].start()]
        blocks=re.findall(r"```[a-zA-Z0-9]*\n(.*?)\n```",pre,flags=re.S)
        if blocks and len(blocks[-1])>300:
            out={first:blocks[-1].strip('\n')+'\n',**out}
    return out
