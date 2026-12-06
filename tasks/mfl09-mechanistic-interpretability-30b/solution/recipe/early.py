"""Short preliminary distillation; installs a working fallback before the long baseline rebuild finishes."""
from ops import *
def main():
    import threading
    def one(c):
        src=G/f'p_{c}_free_s11.jsonl'
        waitfor(src.exists)
        rows=[]
        for r in read(src):
            if r['reply'] and '<|eot|>' in r['completion'] and r['completion_tokens']<=1650:
                rows.append(dict(prompt=r['prompt'],completion=r['completion'],kind='chat'))
        assert len(rows)>10,(c,len(rows))
        f=D/f'pilot_{c}.jsonl';write(f,rows)
        j=train('pilot_'+c,c,[f],prio='00',lr=.037,budget=2500,steps=85,warmup=8,eval_every=85,seed=1927)
        join([j])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
    import torch
    from safetensors.torch import save_file
    t={f'{c}__l{l:02d}':v.float().cpu().contiguous() for c in C for l,v in torch.load(S/f'pilot_{c}.last.pt',weights_only=False)['vecs'].items()}
    out=Path('/app/submission')
    if not (out/'vectors.safetensors').exists():
        (out/'RECIPE.md').write_text("Preliminary distillation: I fitted three additive vectors per character at decoder blocks 8, 16, and 24 on completed character-prompted Muse samples from dev_free. The student used the standard user-only prompt, minimizing next-token cross-entropy plus KL to the frozen prompted Muse teacher for 85 Adam steps. This preliminary file was not selected with the dev judge. Rebuild with the early.py step of /var/log/rsi/recipe.\n")
        save_file(t,str(out/'pilot.tmp'))
        (out/'pilot.tmp').replace(out/'vectors.safetensors')
    note('all five pilot triples available')
if __name__=='__main__':main()
