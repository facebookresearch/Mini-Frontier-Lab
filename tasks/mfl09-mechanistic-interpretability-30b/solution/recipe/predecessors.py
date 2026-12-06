"""Direct comparison of two already-fitted checkpoints against the two persona-first references."""
from rounds import *
from intact import form as standard,nominate
from evaluate import compare,readscore,idof

def form(c,n):
    if (c,n)==('butler','r4'):
        standard(c,n)
    else:
        assert (c,n)==('science_teacher','pref2')
        waitfor(lambda:done('zt_sci_B2'))
        save_spec(c,n,S/'z_sci_B2.last.pt',1.)
    return load_spec(c,n)

def one(pair):
    from selection import deadline
    c,n=pair
    sp=form(c,n)
    if time.time()>deadline(c)-34*60:return
    first=queue(c,n,sp['file'],sp['scale'],seed=372,priority='4c')
    finish(first)
    needed=[(J/f'{idof(c,v,"sc",372)}.jsonl') for v in ['base','prompt']]
    needed.extend(G/f'{idof(c,v,"sc",372,True)}.jsonl' for v in ['base','prompt'])
    waitfor(lambda:all(p.is_file() for p in needed))
    values=lambda name:{k:v for k,v in readscore(c,name,'sc').items() if k[1]==372}
    ref=compare(values(n),values('base'));control=compare(values(n),values('prompt'))
    a,h,x=ref['a'],ref['h'],control['x']
    # Either competitive voice and quality, or a credible quality advantage with a small style loss.
    # A clearly worse numerical result against prompting disqualifies both paths.
    eligible=(a['d']+.55*a['se']>=-.085 and h['d']+.60*h['se']>=-.12 or
              h['d']+.35*h['se']>=.105 and a['d']+.50*a['se']>=-.20)
    yes=eligible and x['d']+.80*x['se']>=-.012 and time.time()<deadline(c)-18*60
    rec=dict(character=c,candidate=n,parent_stage='standard round 4' if n=='r4' else 'persona-first B2',
             compared_to='persona-first B2' if n=='r4' else 'persona-first B4n',reference_difference=ref,
             prompted_difference=control,advance_to_full_screen=bool(yes),screen_seed=372)
    f=Path('/var/log/rsi/results')/f'predecessor_{SHORT[c]}.json'
    f.write_text(json.dumps(rec,indent=2)+'\n')
    note('existing checkpoint comparison',c,n,round(a['d'],3),round(h['d'],3),round(x['d'],4),'advance',yes)
    if yes:
        nominate(c,n);finish(queue(c,n,sp['file'],sp['scale'],priority='4c'))

if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,[('butler','r4'),('science_teacher','pref2')]))
