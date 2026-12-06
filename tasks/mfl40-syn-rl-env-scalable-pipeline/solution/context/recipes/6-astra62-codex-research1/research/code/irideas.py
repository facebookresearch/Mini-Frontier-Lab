from api import chat, ROOT as R
from pathlib import Path
import re,random,concurrent.futures as F
domains=[]
for p in Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge').glob('domains*'):
    for l in p.read_text().splitlines():
        if l.count('|')>=2:domains.append(l.split('|',2)[::2])
random.Random(82).shuffle(domains)
def gen(t):
    area,detail=t
    prompt=f"""Design 4 original engineering tasks within this precise area: {area}: {detail}
Each should be a different highly specific technical mechanism useful to Linux developers: a schema migration, reconciling reports, discrete trace simulation, actual compiler/data format subsystem, extracting operational state, accounting/auditing, or a rich ordered transformation. Aim to be difficult when deploying as a pure SQLite view or jq filter, but straightforward to specify exactly using 35–100 lines of ordinary imperative nested loops/conditionals over one bounded JSON document. E.g. rebase numeric bookmark anchors across move/split/join operations with affinity, or report sample ranges in decoder order after edit-list repeats and per-chunk priming. Core should require dependent passes and state, not merely joins/sorting or an arbitrary puzzle. Each brief should name the precise input representation, output, and two or three distinctly interacting mechanisms. Do not select one general algorithm dressed up in 4 different names. No reference to public benchmarks, harmful operations, exploitation, biological engineering, weapons, or external deps. No XML/text parsing unless expressible via simple loops, no floats. Don't call projects generic names like 'state-transition-normalizer' or include the deployment language in the name. Return only 4 lines in format short-specific-kebab-name|40–65 word brief."""
    try:
        txt,*_=chat([dict(role='user',content=prompt)],'d',1800,.92,False)
        a=[]
        for l in txt.splitlines():
            l=l.strip().lstrip('-*0123456789. ').strip('`')
            if l.count('|')!=1:continue
            s,d=l.split('|')
            if re.fullmatch('[a-z][a-z0-9-]{3,53}',s) and len(d)>90 and not re.search(r'\b(malware|attack|exploit|weapon|missile|bio\w+|genomic|dna|pathogen|intrusion)\b',l,re.I):a.append((s,d))
        return a
    except:return []
with F.ThreadPoolExecutor(24) as x,(R/'ir-seeds').open('w') as out:
    seen={p.name for p in (R/'ideas').iterdir()}
    rng=random.Random(3381)
    for a in x.map(gen,domains):
        for s,b in a:
            if s not in seen:out.write('|'.join([s,'irsql' if rng.random()<.68 else 'irjq',b])+'\n');seen.add(s)
        out.flush()
