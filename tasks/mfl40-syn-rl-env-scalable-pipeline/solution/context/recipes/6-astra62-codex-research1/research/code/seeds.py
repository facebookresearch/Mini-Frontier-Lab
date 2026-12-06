from pathlib import Path
import re,random
r=Path('/app/context/recipes/2-astra62-codex/forge'); out=Path('/tmp/forge')
queue=[]
def add(f,mode):
    lines=(r/f).read_text().strip().splitlines()
    if mode=='perf' and f=='briefperf':random.Random(22).shuffle(lines)
    for l in lines:
        b=l.split('|')
        if len(b)<2:continue
        if re.search(r'exploit|attack|malware|virus|pathogen|weapon|intrusion|evasion',l,re.I):continue
        queue.append((b[0],mode,b[-1]))
add('scale-briefs','perf');add('briefsql','sql');add('briefsource','inverse');add('witness-briefs','inverse');add('briefperf','perf');add('artifact-briefs','inverse')
rr=random.Random(14);rr.shuffle(queue)
(out/'seeds1').write_text('\n'.join('|'.join(l) for l in queue))
print(len(queue))
