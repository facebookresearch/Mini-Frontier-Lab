"""Study the early cue operating point and install a guard-aware preliminary file."""
from rounds import *
from install import put
from evaluate import compare,readscore
import statistics
SCALES={'pirate':.92,'science_teacher':.89,'rhyming_poet':.87}
def create(c):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_cue0.json').exists())
    d=load_spec(c,'cue0');save_spec(c,'softcue',d['file'],SCALES[c])
def screen_one(c):
    create(c);d=load_spec(c,'softcue')
    ids=queue(c,'softcue',d['file'],d['scale'],seed=372,priority='2z')
    finish(ids)
def main():
    with ThreadPoolExecutor(3) as ex:list(ex.map(screen_one,SCALES))
    if all(done('t_'+c+'_r3') for c in C):return
    # All these alternatives use the same questions and seed. The prompt control at seed 11
    # is used only for the interim installation, which is replaced by the backbone milestones.
    picks={}
    for c in C:
        ps=read(J/f'p_{c}_sweep_s11.jsonl');h0=statistics.mean((r.get('coherence') or 1) for r in ps)
        from steering.capability import check
        ctr=read(G/f'p_{c}_capx_s11.jsonl');x0=statistics.mean(float(check(r['reply'],r['answer'])) for r in ctr)
        vals={}
        for n in ['cue0']+(['softcue'] if c in SCALES else []):
            r=readscore(c,n,'sc');a=statistics.mean(v['a'] for v in r.values() if 'a' in v)
            h=statistics.mean(v['h'] for v in r.values() if 'h' in v);x=statistics.mean(v['x'] for v in r.values() if 'x' in v)
            # Each guard is a separate requirement; a large loss in one cannot be offset by
            # a gain in the other. These coarse sampling scales are only for the temporary file.
            risk=max(0.,(h0-h-.07)/.20,(x0-x-.005)/.018)
            vals[n]=[a,h,x,a-1.35*risk]
        n=max(vals,key=lambda k:vals[k][-1]);picks[c]=load_spec(c,n)
        note('preliminary scale choice',c,n,vals)
    if all(done('t_'+c+'_r3') for c in C) or (X/'final_choices.json').exists():return
    gain={c:picks[c]['scale'] for c in C}
    msg='Preliminary file: 85 steps of CE/KL distillation from frozen character-prompted Muse followed by 300 steps on role-first examples. I took a recurring private role reminder from Muse’s own successful completions, placed it before the reasoning, and removed a leading copy of the question when present. The supervised rows used dev_free, correctly answered generated arithmetic items and questions written by Muse. The only learned parameters are the three fp32 offsets at blocks 8, 16 and 24. I chose preliminary per-character scales on dev_sweep and 512 separate arithmetic items at one generation seed: '+str(gain)+'. They are already applied. The research and unattended rebuild scripts are under /var/log/rsi/recipe/ (solve.sh).\n'
    note('checked preliminary installation',put(picks,msg))
if __name__=='__main__':main()
