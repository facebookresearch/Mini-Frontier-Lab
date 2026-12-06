from api import chat,ROOT as R
from pathlib import Path
import re,random,concurrent.futures as F
domains=[]
for p in Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge').glob('domains*'):
    for line in p.read_text().splitlines():
        if line.count('|')>=2:domains.append(line.split('|',2)[::2])
rng=random.Random(17);rng.shuffle(domains)
def do(it):
    area,detail=it
    msg=f"""Domain: {area}: {detail}
Propose 3 distinct original engineering OPTIMIZATION projects for an offline CLI utility, tied to different specific technical mechanisms in this actual domain. Requests should sound like work an engineer doing file conversion, debugging, migration, layout, indexing, scheduling or configuration would receive. Each problem must optimize a *meaningful domain objective* over a finite array of 8–65 integer decisions, with a secondary objective if natural. A Python predicate can check feasibility and score using ordinary integer arithmetic and finite loops (an integer solver can prove the optimum). Avoid interchangeable 'allocate jobs to slots with penalties' formulations: the constraints should implement core format/mechanism details, and require multiple interacting aspects. Suggest a feasible way to construct instances. Aim to challenge expert solvers, not trick them with missing rules. No cyber attacks, biology, weapons, external services or benchmark tasks. Precisely 3 lines, each unique descriptive lowercase-hyphenated slug|one 45–75-word problem brief. Include the mechanism in the slug rather than generic terms like 'optimize-pipeline'."""
    try:
        body,*_=chat([dict(role='user',content=msg)],'d',1450,.87,False)
        res=[]
        for l in body.splitlines():
            l=l.strip().lstrip('-*0123456789. ').strip('`')
            if l.count('|')!=1:continue
            s,b=l.split('|');s=s.strip()
            if re.fullmatch(r'[a-z][a-z0-9-]{3,51}',s) and len(b)>110 and not re.search(r'\b(?:exploit|vulnerability|malware|weapon|missile|bio\w+|dna|pathogen|attack|firearm|bomb)\b',b,re.I):res.append((s,b.strip()))
        return res
    except:return []
with F.ThreadPoolExecutor(20) as ex,(R/'opt-seeds').open('w') as of:
    seen={p.name for p in (R/'ideas').iterdir()}
    for rows in ex.map(do,domains):
        for s,b in rows:
            if s not in seen:of.write(s+'|opt|'+b+'\n');seen.add(s)
        of.flush()
