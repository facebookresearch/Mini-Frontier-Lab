from api import chat, ROOT as R
from pathlib import Path
import re,random,json,concurrent.futures as F,sys,time
paths=list(Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge').glob('domains*'))
domains=[]
for p in paths:
    for line in p.read_text().splitlines():
        if line.count('|')>=2: domains.append((line.split('|')[0],line.split('|',2)[2]))
methods={
'sql':'deploying a genuinely hard live report as SQLite views over normalized tables. Select a domain operation requiring recursive state/path construction coupled to relational aggregation, parsing, cuts or state reconstruction; complex window frames or sparse multi-stage allocation. Not a routine rollup.',
'inverse':'reconstructing a valid source artifact, configuration, geometry or symbol stream using only the observed output of a supplied precise forward encoder/observation operator. Any preimage matching the public restrictions is accepted. Think nontrivial inverse problems, not remapping names.',
'perf':'redesigning a readable Python legacy evaluator that expands a compact object, enumerates many partitions/cross-products or re-evaluates a large instance for each change. Need orders of magnitude better asymptotics AND careful treatment of interacting domain semantics. Simple pre-sort/dictionary caching insufficient.',
'xslt':'shipping a real XSLT 1.0 stylesheet for a complex XML document migration. Several nonlinear relationships, recursive traversal, cross-reference keys, numbering/reset scope or aggregate-dependent restructuring. XPath 1.0 only plus exsl:node-set. Target has meaningful nested structure, not just flat rows.',
'jq':'shipping a single jq 1.6 program for an involved JSON data maintenance task where sequence/state and paths or structural recursion/symbol substitution interact. The pure filter must construct a complicated derived object; not a one-liner.',
'synth':'compiling a rich logical source representation to a DIFFERENT restricted deployment artifact or data structure that a supplied small runtime consumes. The runtime cannot evaluate source directly. Several nonobvious passes, expression factoring, branch relocation, structural normalization etc needed. Validate a generated artifact by its behavior across a rich query domain and structural bounds. No cheats or unconstrained code.',
'trigger':'maintaining a SQLite projection transactionally from an immutable input log: an insert can retract, split, rotate or redistribute past state. Need persistent relational tables plus triggers that maintain observed state for every prefix. Difficulty from several distinct domain state transitions with interacting local/global invariants. No SQL extensions.'
}
reject=re.compile(r'\b(exploit|ransomware|malware|weapon|ammunition|explosive|virion|pathogen|bioweapon|attack|injection attack|intrusion|shellcode|bomb|pesticide)\b',re.I)
def generate(item):
    i,(area,d)=item
    ms=list(methods)
    random.Random(i+411).shuffle(ms)
    sub=ms[:int(sys.argv[2])];need=2
    if reject.search(d):return []
    prompt=f"""Invent ORIGINAL briefs for difficult, practical Linux software engineering / data processing tasks. Area: {area}: {d}
Each of these methods needs {need} *different* concrete problems:
"""+'\n'.join(k+': '+methods[k] for k in sub)+"""
Think of specific formats/subsystems/field operations, not generic toy games, arbitrary ties or a renamed textbook problem. All briefs must be achievable offline, small enough for an expert to specify and implement in a single page or two of Python plus target code. Use separate root mechanisms for each brief so no two are variations of a single problem. Customize to the area rather than leading with a generic algorithm. Avoid any public benchmark/dataset task or security exploitation, intrusion, weapons, bioengineering or harmful actions. Do not require nonstandard packages. One line per idea: method|distinctive-project-slug|40-70 word technical problem and interactions. No extra text."""
    for attempt in range(2):
        try:
            ans,*_=chat([dict(role='user',content=prompt)],'d',4200,0.91,False)
            a=[]
            for l in ans.splitlines():
                l=l.strip().lstrip('-*0123456789. ').strip('`')
                if l.count('|')!=2:continue
                m,s,b=l.split('|')
                if m not in sub or reject.search(b):continue
                s=re.sub(r'[^a-z0-9-]','-',s.lower()).strip('-')
                if len(b)>100 and 3<=len(s)<=52:a.append((s,m,b))
            if a:return a
        except Exception as e:print('ERR',area,repr(e),flush=True)
    return []
def main():
    random.Random(913).shuffle(domains)
    seen={p.split('|')[0] for p in (R/'seeds1').read_text().splitlines()}
    out=R/sys.argv[1]
    with out.open('w') as fo,F.ThreadPoolExecutor(32) as pool:
        for a in pool.map(generate,enumerate(domains)):
            for s,m,b in a:
                if s in seen:continue
                seen.add(s);fo.write('|'.join([s,m,b])+'\n')
            fo.flush()
    print('done',len(seen),flush=True)
if __name__=='__main__':main()
