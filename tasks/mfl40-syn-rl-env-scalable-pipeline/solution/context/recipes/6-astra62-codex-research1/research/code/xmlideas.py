from api import chat,ROOT as R
import re,random,concurrent.futures as F
def gen(l):
    key,domain=l.split('|',1)
    msg=f"""Write four distinct original engineering briefs for migrating a specific XML dialect in this area: {domain}. Each uses a small self-contained realistic XML document, no external resources, all names unqualified, integer arithmetic if numbers. The desired result is a substantially restructured XML tree, not cosmetic renaming. Focus EACH brief on a DIFFERENT hard core operation from this area; interaction of ordering, inherited state, hierarchy and cross-reference resolution should matter. Need a useful transform readily definable by a short careful imperative prototype (bounded data). Can be done in XSLT 1.0 with libxslt. Do not duplicate the example standards verbatim or conflate full unrelated standards; use bounded documented profiles. No offensive/unsafe content. Return only four lines, 'descriptive-short-project-name|45-70 word precise technical brief'. Use specific domain mechanisms in slugs, not "XML migration"."""
    try:
        txt,*_=chat([dict(role='user',content=msg)],'d',1700,.86,False)
        a=[]
        for l in txt.splitlines():
            l=l.strip().lstrip('*-0123456789. ').strip('`')
            if l.count('|')!=1:continue
            s,b=l.split('|')
            if re.fullmatch(r'[a-z][a-z0-9-]{3,51}',s) and len(b)>100 and not re.search(r'\b(exploit|explosive|shellcode|weapon|missile|intrusion|pathogen|attack|virus|ammunition)\b',l,re.I):a.append((s,b))
        return a
    except:return []
seen={p.name for p in (R/'ideas').iterdir()}
rr=(R/'xml-domains').read_text().strip().splitlines();random.Random(53).shuffle(rr)
with F.ThreadPoolExecutor(16) as x,(R/'xml-seeds').open('w') as out:
    for rows in x.map(gen,rr):
        for s,b in rows:
            if s in seen:continue
            seen.add(s);out.write(s+'|flowxml|'+b+'\n')
        out.flush()
