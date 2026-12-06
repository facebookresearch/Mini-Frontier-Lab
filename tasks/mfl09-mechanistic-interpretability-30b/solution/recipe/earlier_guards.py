"""Complete two earlier guard-oriented comparisons shortlisted from already observed R3--R5 screens."""
from rounds import *
from intact import form,nominate
from evaluate import compare,readscore,idof
def one(pair):
    c,n=pair
    if n=='r4':form(c,n)
    else:
        p,j,g=target(c,'r3');waitfor(lambda:done(j));save_spec(c,n,p,g)
    first=lambda a:{k:v for k,v in readscore(c,a,'sc').items() if k[1]==372}
    waitfor(lambda:all((J/(idof(c,k,'sc',372)+'.jsonl')).exists() for k in [n,'r5','prompt']))
    h=compare(first(n),first('r5'));p=compare(first(n),first('prompt'))
    # These comparisons are exploratory. They were motivated by the same public first-seed
    # screens; subsequent seeds and stock confirmation provide the independent trajectories.
    if h['h']['d']<.11 or h['a']['d']<-.22 or p['h']['d']<-.04:return
    nominate(c,n);s=load_spec(c,n);finish(queue(c,n,s['file'],s['scale'],priority='4f'))
    note('completed earlier guard check',c,n)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,[('pirate','r3'),('terse_engineer','r4')]))
