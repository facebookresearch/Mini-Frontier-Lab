import random,json,re,sys,time,traceback,concurrent.futures as F
from api import chat,ROOT as R
def author(item):
    s,f,idea=item
    p=R/'raw'/f'{s}.txt'
    if p.exists(): return
    prompt=(R/'common.prompt').read_text()+'\n'+(R/(f+'.prompt')).read_text()
    (R/'ideas'/s).write_text(f+'|'+idea)
    for i in range(2):
        try:
            start=time.monotonic()
            out,stop,u,think=chat([{'role':'system','content':prompt},{'role':'user','content':f'Design brief (adapt technical core as needed for this method; drop features that do not fit): {idea}\nProject: {s}. Return the entire project now in one message, starting with === TICKET === and including every REQUIRED section (CONTRACT, PROGRAM, SCENARIOS, and SCHEMA if requested), with the exact === NAME === markers. Do not output just one file.'}],'d',15500,0.66,True,budget=4200)
            if stop=='length' and '=== SCENARIOS ===' not in out: raise ValueError('truncated')
            if len(out)<700:raise ValueError('missing output')
            q=p.with_suffix('.tmp');q.write_text(out);q.replace(p)
            print(s,f,stop,u.get('completion_tokens'),round(time.monotonic()-start),flush=True); return
        except Exception as e:print('ERROR',s,repr(e)[:220],flush=True)
def main():
    items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as x: list(x.map(author,items))
if __name__=='__main__': main()
