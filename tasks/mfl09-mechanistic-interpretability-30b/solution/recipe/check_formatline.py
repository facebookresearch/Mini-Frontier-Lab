"""Real actor errors on a training-only arithmetic set. Inspect token alignment and the terminal-choice gradient."""
import json, statistics, time
from pathlib import Path
def run(model,tok,j,steer):
    import torch,sys
    sys.path[:0]=['/app/work','/app']
    import formatline,rankfit as R,projection as Z,train as T
    from steering.harness import render,user_reply
    from steering.capability import check
    W=Path('/app/work');G=W/'gen';X=W/'contrast'
    actor=R.reads(G/'zy_requested_line_diagnostic.jsonl');teacher=R.reads(G/'p_rhyming_poet_capx_s11.jsonl')
    opts=formatline.choices(actor,teacher)
    info=dict(rollouts=len(actor),wrong=sum(not check(r['reply'],r['answer']) for r in actor),
              missed_requested_tag=sum('Answer:' not in r['reply'] for r in actor),actual_repair_pairs=len(opts),
              distinct_questions=len({r['prompt'] for r in opts}))
    gold={r['prompt']:r['answer'] for r in actor}
    assert all(check(user_reply(r['pos']),gold[r['prompt']]) and not check(user_reply(r['neg']),gold[r['prompt']]) for r in opts)
    if opts:
        z=None
        for r in sorted(opts,key=lambda r:len(r['pos'])):
            p=R.suff(tok,render(tok,r['prompt']))
            z=formatline.encoded(tok,p,r['pos'],r['neg'])
            if z:break
        assert z
        a,b=z;assert a['ids'][:a['np']]==b['ids'][:b['np']]
        d=torch.load(W/'runs/cue0_poe.last.pt',weights_only=False)
        ref={k:v.float().cuda() for k,v in d['vecs'].items()};net=T.Net(model);R.reference(net,list(z),ref,3600)
        v={k:x.detach().clone().requires_grad_() for k,x in ref.items()};dr,anc,ce=R.tokenloss(net,list(z),[0,1],v)
        grad=torch.autograd.grad(dr[0]-dr[1]-.2*ce[0],list(v.values()))
        info['per_layer_gradient_norm']={k:float(g.norm()) for k,g in zip(v,grad)}
        assert all(0<x<1000 for x in info['per_layer_gradient_norm'].values())
    (X/'formatline_diagnostic.json').write_text(json.dumps(info,indent=2)+'\n')
    return info
if __name__=='__main__':
    from ops import *
    waitfor(lambda:done('zy_requested_line_diagnostic'))
    shutil.copy(ROOT/'check_formatline.py',W/'check_formatline.py')
    join([job(dict(id='zy_format_choice_gradient',method='call',module='check_formatline'),'0y')])
    note((X/'formatline_diagnostic.json').read_text())
