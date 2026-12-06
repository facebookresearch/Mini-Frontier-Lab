from concurrent.futures import ThreadPoolExecutor
import json,os,re,time,traceback
from api import ROOT,chat
from sharedhash import digest
from sections import parse
from refine import serialized
from tickets import FMT
RULES = re.compile(r'(?:do (?:\*\*)?not(?:\*\*)? prescribe|claim untested|no hand.computed examples|no sample output|unverified|see SCENARIOS|authoring|data placeholders|execute the first test case|private (?:verifier|scenarios?)|hidden tests|(?:/work/)?(?:^|\s|`)(?:fixed|project|test)/|test/scenarios\.py|\.\.\/solution/|\b(?:this|the) ticket (?:should|only states)|no reference (?:implementation|solution) is (?:shown|provided))',re.I|re.M)
FOOTERS=['\n\nA worked invocation and its input files are available in `/work/EXAMPLE.md`','\n\nThe repository is installed in `/work`. The repaired project','\n\nThe application enables `PRAGMA foreign_keys=ON`','\n\nThe supplied `/work/example.json` and `/work/example-plan.json`']
def split(text):
    for f in FOOTERS:
        if f in text:
            a,b=text.rsplit(f,1);return a,f+b
    return text.rstrip(),'\n'
SYS="""Inspect the public ticket for misleading author-side instructions or a packaging path that is not in the real starting checkout. The output is a minimal targeted copyedit in JSON {"edits":[{"before":"exact unique substring of the ticket", "after":"replacement or empty"}]}. Remove stray directives about how to AUTHOR a ticket, e.g. 'do not prescribe an algorithm', 'do not write example output', 'see SCENARIOS', 'no hand-computed examples'. Direct the engineer to the actual required deliverables. The footer gives authoritative real locations of any verified examples and need not be repeated. If the ticket says private test drivers/fixed implementations are available in the checkout or tells the engineer to run them, correct that path/claim using the ACTUAL file listing; remove author-only sentences if no valid public equivalent exists. Remove a verification-section description of private harness internals if it merely restates public requirements; if it includes an observable contract, preserve that content. Do not add any new command or claim about a public test suite. Where scope is clear preserve exact behavior, ordering, field names and limits. A legitimately new output path is allowed. If the stated task itself is fundamentally different from the implemented one, DO NOT silently rewrite the task: return no edits, as this goes to technical rework. Do not rewrite the whole ticket just for style. Claims about a real public baseline or running the installed executable as an ordinary user are useful. Preserve them. Omit unchanged spans. Empty list if no concrete issue."""
def run(t,key):
    log=ROOT/'hygiene'/t.name/key;log.mkdir(parents=True,exist_ok=True)
    try:
        text=(t/'instruction.md').read_text();core,footer=split(text)
        root=t/'environment/project'
        if not root.is_dir():root=t/'environment/work'
        paths='\n'.join('/work/'+str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
        msg='Public file inventory:\n'+paths+'\n\nAlready supplied by deployment footer:\n'+footer+'\n\nEditable ticket only:\n'+core
        val,stop,_=chat([dict(role='system',content=SYS),dict(role='user',content=msg)],'d',5500,0.18,False,json_mode=FMT)
        edits=json.loads(val)['edits'];changed=core
        for e in edits:
            a,b=e['before'],e['after']
            if a==b:continue
            if not a.strip() or changed.count(a)!=1:raise ValueError('span not unique')
            changed=changed.replace(a,b,1)
        if changed==core:
            (log/'done').write_text('no change');return
        changed=re.sub(r'\n{4,}','\n\n\n',changed).strip()
        if len(changed)<100:raise ValueError('unusable proposed text')
        (log/'edits.json').write_text(json.dumps(edits,indent=1))
        a=ROOT/'improvelocks'/t.name
        try:a.mkdir()
        except FileExistsError:return
        try:
            if digest(t)!=key:return
            source=ROOT/'revisions'/t.name/'final.txt'
            if not source.is_file():return
            parts=parse(source.read_text())
            (log/'old-source.txt').write_text(source.read_text())
            parts['TICKET']=changed+'\n'
            new=source.with_suffix('.clean-new');new.write_text(serialized(parts))
            target=t/'instruction.md';tmp=target.with_suffix('.clean-new')
            tmp.write_text(changed+footer)
            os.replace(new,source);os.replace(tmp,target)
            (log/'done').write_text(digest(t))
            print(time.strftime('%H:%M:%S'),t.name,len(edits),flush=True)
        finally:a.rmdir()
    except Exception:(log/'error').write_text(traceback.format_exc()[-900:])
def main():
    active={};seen=set()
    with ThreadPoolExecutor(max_workers=12) as p:
        while True:
            for t in sorted((ROOT/'reviewed').iterdir()):
                if t.name.startswith('.') or not (t/'instruction.md').exists():continue
                core,_=split((t/'instruction.md').read_text())
                if not RULES.search(core) or (ROOT/'improvelocks'/t.name).exists():continue
                k=digest(t);d=ROOT/'hygiene'/t.name/k
                if k in seen or (d/'done').exists():continue
                if len(active)>=12:break
                seen.add(k);active[p.submit(run,t,k)]=t.name
            for f in list(active):
                if f.done():f.result();del active[f]
            time.sleep(7)
if __name__=='__main__':main()
