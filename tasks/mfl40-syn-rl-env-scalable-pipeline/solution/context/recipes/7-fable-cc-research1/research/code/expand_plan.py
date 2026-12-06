"""New one-line briefs for the plan family (method B2), one call per domain area, written by the served 27B (fast lane).
   python3 expand_plan.py  -> briefs_plan2.txt"""
import concurrent.futures as F, re, random
from api import chat, ROOT
src=(ROOT/"expand.py").read_text()
areas=src[src.index('AREAS="""')+9:src.index('""".strip().splitlines()')].strip().splitlines()
old=[l.split("|",2) for l in (ROOT/"briefs_plan.txt").read_text().splitlines() if l.strip()]
existing=set(l.split("|")[1] for l in (ROOT/"briefs_all.txt").read_text().splitlines() if l.strip())|set(o[1] for o in old)
EX="\n".join(f"{o[1]}|{o[2]}" for o in old[:4])
def work(l):
    s,d=l.split("|",1)
    msg=f"""You design one-line briefs for ORIGINAL, hard operational planning / synthesis / optimization exercises. Each brief later becomes a task: write an optimizer command that reads one instance JSON file and prints a plan; a public validator checks feasibility and computes an exact lexicographic score vector.
Domain: {d}

Write 3 briefs, each about a DIFFERENT concrete planning mechanism taken from this domain. Each brief: 45-70 words; it names the concrete artifact that is planned, four or five interacting constraint families, a two- or three-level lexicographic objective, the reason greedy choices fail, and what the plan contains. Not a cosmetic variant of bin packing, knapsack, shortest path, assignment, travelling salesman or textbook job-shop puzzles; no benchmark clones; nothing offensive or attack-related. Style examples:
{EX}

Output exactly 3 lines, each `slug|brief` where slug is a distinctive lowercase hyphenated name of 2-4 words (no numbering, no extra text)."""
    for i in range(3):
        try:
            body,reason,usage,_=chat([dict(role="user",content=msg)],"q",1200,0.9,False,timeout=600)
            out=[]
            for x in body.splitlines():
                x=x.strip().lstrip("-*0123456789. ").strip("`")
                if "|" not in x: continue
                slug,b=x.split("|",1); slug=re.sub(r"[^a-z0-9-]","-",slug.strip().lower()).strip("-"); slug=re.sub(r"-+","-",slug)
                if 3<len(slug)<40 and len(b)>150: out.append((slug,b.strip()))
            if len(out)>=2: return s,out
        except Exception as e: print("ERR",s,e,flush=True)
    return s,[]
res=[]
with F.ThreadPoolExecutor(48) as ex:
    for s,out in ex.map(work,areas):
        for slug,b in out:
            if slug in existing: slug=slug+"-plan"
            if slug in existing: continue
            existing.add(slug); res.append(f"plan|{slug}|{b}")
random.Random(7).shuffle(res)
(ROOT/"briefs_plan2.txt").write_text("\n".join(res)+"\n")
print(len(res),"new plan briefs from",len(areas),"areas")
