from api import chat,ROOT as R
import concurrent.futures as F,sys,random,re
kind=sys.argv[1]
criteria={
'make':'''a real GNU Make 4.3 packaging/build preflight include fragment. Inputs are word-list variables (labels, paths and grouped per-unit facts); result is an ordered word plan consumed by another Make target. Each core calculation must be different from simple topological closure: combine domain-specific order/eligibility, scoped overrides, name ownership shadowing, re-emission, constrained scheduling or removal with dependent passes. Make it a practical engineering problem. Field keys and tokens are ASCII atoms without whitespace, colon, wildcard, dollar or shell syntax; integer arithmetic unnecessary. The task is about actual graph/metadata policy, not authoring a generic interpreter.''',
'sed':'''a standalone GNU sed maintenance filter running on logs or source-like structured text in a small offline image. Input is ASCII lines. Use one-pass state, strings, an associative map, and bounded stacks/queues if needed. Each problem must focus on a DISTINCT substantive parsing/rewriting operation, not token renaming. Choose realistic formats with line-level syntax, sourced from this technical area. Powerful tasks combine region tracking, lookbehind/deferral, dependencies, shadowing/resolution or exact preservation of untouched records. May emit buffered records at end. Avoid numeric arithmetic or Unicode (not readily portable in sed). Domain text should have its own useful contract. You can use a bounded, documented dialect, not claim full standard conformance.''',
'printps':'''a printer-resident PostScript Level 3 preflight/layout procedure transforming a structured job ticket into a vector display list. Given integer dimensions and domain records, determine EXACT ordered geometric marks / clipped paths / placement or color regions. Keep it practical and domain-specific for a real publishing, scientific plotting, printing, cartographic or typesetting workflow. Each idea must require a genuinely different spatial/combinatorial algorithm (tiling, cut topology, hatch intersection, hierarchy layout, occlusion, placement, geometric accounting, panel strip folding, reprographics artifacts, glyph paths etc), NOT just repainting the same grid in different colors. Use only deterministic integer operations. Can be a bounded profile of a richer process.'''}[kind]
def gen(domain):
    prompt=f"Design 3 materially DIFFERENT ORIGINAL Linux engineering tasks for {criteria} Technical area: {domain}. Output 3 lines only: specific-kebab-slug|45-65 word domain brief with input, core operation/interactions and result. Avoid benchmark names, offense, biological engineering, weapons or hazardous operations. No boilerplate slugs such as normalize-stream or input-to-output. Do not include the target implementation language in the name."
    try:
        txt,*_=chat([dict(role='user',content=prompt)],'d',1400,.91,False)
        out=[]
        for line in txt.splitlines():
            z=line.strip().lstrip('-*123. ').strip('`')
            if z.count('|')!=1:continue
            s,b=z.split('|')
            if re.fullmatch(r'[a-z][a-z0-9-]{4,52}',s) and len(b)>90 and not re.search(r'\b(exploit|attack|malware|weapon|intrusion|gun|genome|pathogen|military)\w*\b',line,re.I):out.append((s,b))
        return out
    except Exception as e:print(e);return []
domains=(R/(kind+'-domains')).read_text().strip().splitlines();random.Random(417).shuffle(domains)
seen={p.name for p in (R/'ideas').iterdir()}
with F.ThreadPoolExecutor(18) as ex,(R/(kind+'-seeds')).open('w') as f:
    for out in ex.map(gen,domains):
        for s,b in out:
            if s not in seen:seen.add(s);f.write(s+'|'+kind+'|'+b+'\n')
        f.flush()
