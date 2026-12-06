from packx import *
from structured import call
from sections import serialize
import threading
def repair(slug):
    rd=R/'repairs'/slug;rd.mkdir(exist_ok=True)
    p=R/'raw'/f'{slug}.txt'
    method,idea=(R/'ideas'/slug).read_text().split('|',1)
    problem=(R/'progress'/(slug+'.err')).read_text()
    raw=p.read_text();sec=parse(raw)
    needed=['TICKET']+(['SCHEMA'] if method in ('sql','trigger') else [])+['CONTRACT','PROGRAM','SCENARIOS']
    # Recover presentation-only failures locally first.
    try:
        if set(needed)<=set(sec) and ('invalid syntax' in problem or 'missing ' in problem):
            fixed=serialize(sec); cap=buildx(slug,fixed)
            wr(rd/'final.txt',fixed);wr(R/'meta'/(slug+'.json'),json.dumps(cap|{'repair':'parse'}))
            print('PARSE_OK',slug,flush=True);return
    except Exception as e:problem=str(e)
    for a in range(1,4):
        if (R/'candidates'/slug).exists():return
        full=len(sec)<len(needed)-1 or (not sec)
        msgs=[dict(role='system',content=(R/'common.prompt').read_text()+'\n'+(R/(method+'.prompt')).read_text()+
            """\nYou are fixing an original task after actual validation. Output as a JSON object of section bodies (no delimiters/fences). Keep the engineering problem challenging and coherent. Preserve the public model when it is well-defined. For a differential mismatch repair the incorrect implementation; for an out-of-domain fixture repair its construction in a way that retains the challenging mechanism; never remove legitimate edge cases or weaken validation. Every required section must be complete after the patch. Use the literal string KEEP for a field that is correct and should not change; do not use KEEP for missing or broken sections. Treat an incomplete draft as design material; finish it. Use helper functions and concise documentation rather than very long literals. All inter-file APIs must follow requested signatures.""")]
        msg=f'Project {slug}. Design: {idea}\n\nPresent sections {list(sec)}. Required: {needed}.\nCaptured failure:\n{problem[-3400:]}\n\nDraft:\n'+(serialize(sec) if sec else raw[:15000])
        msgs.append(dict(role='user',content=msg+'\nPlease output the repairs in the JSON object.'))
        try:
            patch,u=call(msgs,needed,limit=16300,budget=3300 if a==1 else 4500,temp=0.32 if a==1 else 0.5)
            for k,v in patch.items():
                if v.strip() not in ('','KEEP','UNCHANGED','(unchanged)'):sec[k]=v
            raw=serialize(sec);wr(rd/f'r{a}.txt',raw)
            cap=buildx(slug,raw);wr(rd/'final.txt',raw);wr(R/'meta'/(slug+'.json'),json.dumps(cap|{'repair':a}))
            print('FIXED',slug,a,flush=True);return
        except Exception as e:
            problem=traceback.format_exc()[-4300:];wr(rd/f'error{a}',problem)
            print('RETRY',slug,a,str(e)[:120].replace('\n',' '),flush=True)
    wr(rd/'exhausted','3\n')
def main():
    scheduled=set()
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex:
        while True:
            for p in (R/'progress').glob('*.err'):
                s=p.stem
                if s in scheduled or (R/'candidates'/s).exists() or (R/'repairs'/s/'exhausted').exists():continue
                scheduled.add(s);ex.submit(repair,s)
            time.sleep(1.5)
if __name__=='__main__':main()
