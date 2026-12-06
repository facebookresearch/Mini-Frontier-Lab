import concurrent.futures as F,json,re,time
from pathlib import Path
from api import ROOT,chat
known=[]
for p in ROOT.glob('brief*'):
    if p.is_file():known.extend(l.split('|')[0] for l in p.read_text().splitlines() if '|' in l)
avoid=', '.join(known)
prompt="""You propose original and genuinely hard terminal engineering exercises. You'll receive niche anchors for distinct tasks, a family/profile and a list of already-covered names to avoid. Output a JSON object {"ideas":[{"name":"specific-lowercase-hyphen-command","brief":"65-110 word detailed technical brief"}]}. Provide exactly one coherent distinct job per semicolon-separated anchor, in order. If an anchor overlaps an already-covered name OR another anchor, replace it with a different technical mechanism from the broader field, not just another interface. No renaming the same problem. Anchor in real local open file formats or APIs where useful. Strong difficulty comes from nonlocal reasoning, correct data structures, binary semantics, global constraints, several interacting boundaries, or a genuine systems bug; not undocumented expectations. Choose a bounded exact contract an engineer can implement and tests can independently exercise across new inputs; avoid vague 'simulate' without explicit semantics. Use original problems unconnected to benchmarks. No network, offensive security, exploit development, weapons or biology. 'repo' tasks are multi-file real repairs in the specified environment; 'source' tasks include a forward source module as normative data; 'perf' tasks need a genuine 100x+ algorithmic gap from an honest naive reference; 'plan' tasks expose a public feasibility replay and minimize any optimal, integer objective. CLI tasks should concern a distinct technical domain and be challenging for experienced code agents."""
def process(line):
    typ,field,anchors=line.split('|',2);out=ROOT/'brain'/(field+'.json')
    if out.exists():return
    for attempt in range(3):
        try:
            text,stop,usage=chat([dict(role='system',content=prompt),dict(role='user',content=f'Family/profile {typ}; field {field}.\nNiche anchors: {anchors}\nExisting task names (avoid same core problem): {avoid}')],'d',5600,0.71,False,json_mode=True)
            obj=json.loads(text);ideas=obj['ideas']
            if not isinstance(ideas,list) or len(ideas)<4:raise ValueError('bad proposals')
            good=[(x['name'],x['brief'].replace('\n',' ').replace('|',' ')) for x in ideas if re.fullmatch('[a-z][a-z0-9-]{4,55}',x['name'])]
            out.write_text(json.dumps(dict(family=typ,ideas=good),indent=1))
            print(field,len(good),flush=True);return
        except Exception as e:print(field,str(e)[-120:],flush=True)
with F.ThreadPoolExecutor(max_workers=25) as pool:list(pool.map(process,(ROOT/'fields').read_text().splitlines()))
used=set(known);bags={}
for p in sorted((ROOT/'brain').glob('*.json')):
    d=json.loads(p.read_text());fam,*prof=d['family'].split(':')
    for name,brief in d['ideas']:
        if name in used:continue
        used.add(name);bags.setdefault(fam,[]).append('|'.join([name,*prof,brief]))
for fam,lines in bags.items():
    (ROOT/('extra-'+fam)).write_text('\n'.join(lines)+'\n')
