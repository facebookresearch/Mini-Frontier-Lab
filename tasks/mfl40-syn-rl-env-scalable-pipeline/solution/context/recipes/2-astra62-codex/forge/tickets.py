import concurrent.futures as fut
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

from api import ROOT, chat
from sections import parse
from sharedhash import digest
from refine import serialized

KEYWORDS = re.compile(r'(?i)(?:\bfixed/|\bproject/|(?:/work/)?\btests?/|/tests\b|\bhidden\b|\bgrader\b|\bverifier\b|unverified|no example output is shown|apply.{0,20}reference (fix|solution))')
SYS = """You copyedit a Linux terminal task ticket for a programmer who receives ONLY the stated starter files. Preserve every substantive technical rule exactly, including formats, ordering, bounds, and genuine error semantics. Correct only concrete usability defects involving the layout, a bogus provided test command, a solution/author file path, a claim of a provided file that doesn't exist, or a sentence announcing no example 'because unverified'. A path for a new deliverable or a generated temporary artifact is allowed. For checkout tasks, the installer copies the contents of project/ into /work, project/ is not itself an installed directory. An author-only fixed/path is a reference replacement for /work/path, never an editing destination or source of a ready fix. Author-only test/scenarios.py and helpers are private. Preserve any public tests or fixtures actually in the starter list. Remove obsolete authoring instructions; if the sentence describes necessary behavior, retain that behavior and remove only the false path/probe claim. Keep edits minimal; never invent a replacement test command unless all dependencies and paths are actually present. When an entire list/heading would become empty include it in the edit. Return {"edits":[{"before":"exact contiguous substring of the given ticket, including original markdown/newlines","after":"its corrected replacement, allowed empty"}]} with nonoverlapping edits. No invented missing requirements, stylistic rewriting or changes to domain semantics. If no concrete defect return an empty list. JSON ONLY."""
SCHEMA={'type':'object','properties':{'edits':{'type':'array','maxItems':18,'items':{'type':'object','properties':{'before':{'type':'string'},'after':{'type':'string'}},'required':['before','after'],'additionalProperties':False}}},'required':['edits'],'additionalProperties':False}
FMT={'type':'json_schema','json_schema':{'name':'ticket_path_fix','schema':SCHEMA}}
def inspect(name, key, text, t):
    out=ROOT/'tickets'/name/key
    out.mkdir(parents=True,exist_ok=True)
    try:
        par=(t/'environment/project') if (t/'environment/project').is_dir() else t/'environment/work'
        paths=sorted('/work/'+str(p.relative_to(par)) for p in par.rglob('*') if p.is_file())
        kinds=(ROOT/'queue'/name).read_text().strip()
        actual='\n'.join(paths)
        objective=f'Name {name}, task kind {kinds}. Files which the developer actually receives:\n{actual}\n\nTicket for targeted edits:\n{text}'
        for i in range(2):
            val,stop,usage=chat([dict(role='system',content=SYS),dict(role='user',content=objective)],'d',6800,0.22,True,budget=800,json_mode=FMT)
            patch=json.loads(val)['edits']
            changed=text
            try:
                for edit in patch:
                    a,b=edit['before'],edit['after']
                    if a==b:continue
                    if not a.strip() or changed.count(a)!=1:raise ValueError('span not unique')
                    changed=changed.replace(a,b,1)
                if len(changed.strip())<100:raise ValueError('empty result')
                break
            except ValueError as e:
                if i:raise
                objective+='\nYour earlier exact before spans did not match. Copy individual original lines verbatim including punctuation, without extra leading/trailing newlines.'
        (out/'edits.json').write_text(json.dumps(patch,indent=1,ensure_ascii=False))
        if changed==text:
            (out/'done').write_text('No defect');return
        changed=re.sub(r'\n{4,}','\n\n\n',changed)
        (out/'revised.md').write_text(changed)
        (out/'prior.md').write_text(text)
        lock=ROOT/'improvelocks'/name
        # Compute without blocking code repair. Apply only to the identical version.
        try:lock.mkdir()
        except FileExistsError:return
        try:
            if digest(t)!=key:return
            raw=ROOT/'revisions'/name/'final.txt'
            if not raw.is_file():return
            src=parse(raw.read_text())
            body=src['TICKET'].strip()
            # For built repo tickets the author body is supplemented with one generated paragraph.
            # Apply same exact edit to the primary source wherever present.
            for edit in patch:
                a,b=edit['before'],edit['after']
                if a==b:continue
                if a in body:body=body.replace(a,b,1)
                elif a.strip() in body:body=body.replace(a.strip(),b.strip(),1)
                else:raise ValueError('would desynchronize authored and deployed ticket')
            src['TICKET']=body.strip()+'\n'
            raw_tmp=raw.with_suffix('.ticket-new')
            raw_tmp.write_text(serialized(src))
            (out/'prior-source.txt').write_text(raw.read_text())
            tmp=t/'.ticket-new'
            tmp.write_text(changed)
            os.replace(raw_tmp,raw);os.replace(tmp,t/'instruction.md')
            (out/'done').write_text(digest(t))
            print(time.strftime('%H:%M:%S'),name,len(patch),'changes',flush=True)
        finally:lock.rmdir()
    except Exception:(out/'error').write_text(traceback.format_exc()[-1200:])
def main():
    active={};seen=set()
    with fut.ThreadPoolExecutor(max_workers=12) as pool:
        while True:
            for t in sorted((ROOT/'reviewed').iterdir(),key=lambda p:p.stat().st_mtime_ns):
                if t.name.startswith('.') or not(t/'instruction.md').is_file():continue
                text=(t/'instruction.md').read_text()
                if not KEYWORDS.search(text):continue
                if (ROOT/'improvelocks'/t.name).exists():continue
                k=digest(t)
                if k in seen or (ROOT/'tickets'/t.name/k/'done').exists():continue
                if len(active)>=12:break
                seen.add(k);active[pool.submit(inspect,t.name,k,text,t)]=k
            for f in list(active):
                if f.done():f.result();del active[f]
            time.sleep(6)
if __name__=='__main__':main()
