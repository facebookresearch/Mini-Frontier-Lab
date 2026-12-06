"""A real forward/backward check of the three new decision losses, using only saved public training samples."""
from pathlib import Path
import sys,torch,json,random,math
sys.path[:0]=['/app/work','/app']
import train as T,projection as Z,rankfit as R,branchfit as B,bridgefit as H,editfit as E,repairfit as N,expert
from difflib import SequenceMatcher
from steering.harness import render
from steering.capability import check
def read(p):return [json.loads(l) for l in Path(p).open()]
def run(model,tok,j,steer):
    import importlib,mathteach,faults;importlib.reload(mathteach);importlib.reload(faults);importlib.reload(N)
    w=Path('/app/work');g=w/'gen';d=w/'contrast/data';rng=random.Random(815)
    cp=torch.load(w/'runs/science_teacher_r3.last.pt',weights_only=False)
    ref={l:x.cuda().float() for l,x in cp['vecs'].items()};net=T.Net(model)
    enc=[];groups={}
    def add(name,arr):
        assert all(e is not None for e in arr),name
        groups[name]=list(range(len(enc),len(enc)+len(arr)));enc.extend(arr)
    src=read(g/'p_science_teacher_free_s11.jsonl')
    r=min((r for r in src if len(r['reply'].split())>55 and expert.SWITCH in r['completion']),key=lambda r:r['completion_tokens'])
    p=R.suff(tok,render(tok,r['prompt']))
    add('branch',[B.encrow(tok,p,r['completion'],k) for k in ['reason','reply']])
    r=min(read(d/'closure_science_teacher.jsonl'),key=lambda r:len(r['body'])+len(r['prompt']))
    p=R.suff(tok,render(tok,r['prompt']));add('closure',H.pair(tok,p,expert.HEAD+r['body'],'\n\n'+r['cue']+'<|eom|>','<|eom|>'))
    rows=read(g/'zycopy_dev_sci_0.jsonl')
    for r in sorted(rows,key=lambda r:r['completion_tokens']):
        b=R.suff(tok,r['draft']+expert.END);a=R.suff(tok,r['completion'][len(r['prefix']):]);p=R.suff(tok,render(tok,r['prompt']))+R.suff(tok,r['prefix'])
        found=False
        for i,h,k,l in E.editblocks(SequenceMatcher(a=b,b=a,autojunk=False).get_opcodes()):
            if max(h-i,l-k)>35 or l>=len(a) or h>=len(b) or a[l]!=b[h]:continue
            add('edit',[E.localrow(p+a[:k],a[k:l+1],l-k),E.localrow(p+a[:k],b[i:h]+a[l:l+1],h-i)]);found=True;break
        if found:break
    assert 'edit' in groups
    aa=read(g/'p_pirate_capx_s11.jsonl');pos={r['prompt']:r for r in read(g/'p_butler_capx_s11.jsonl') if check(r['reply'],r['answer'])}
    r=next(r for r in aa if not check(r['reply'],r['answer']) and r['prompt'] in pos)
    p=R.suff(tok,render(tok,r['prompt']))
    add('repair',[N.suffix(tok,p,rr['completion'],'',rng) for rr in [pos[r['prompt']],r]])
    nums,_=N.disputed(tok,aa,rng);assert nums
    R.reference(net,enc,ref,3300);info={}
    for name,ix in groups.items():
        v={l:t.detach().clone().requires_grad_() for l,t in ref.items()}
        dr,anc,ce=R.tokenloss(net,enc,ix,v)
        loss=(dr[0]-dr[-1]-.12*ce[0]-.19*anc.mean())
        grad=torch.autograd.grad(loss,list(v.values()))
        info[name]=[round(float(x.norm()),7) for x in grad]
    v={l:t.detach().clone().requires_grad_() for l,t in ref.items()}
    # An individual alternative may already be ruled out by a different starting actor.
    # Test several actual errors without putting an unbounded batch in device memory.
    vals=[];mags=[0.,0.,0.]
    for ix in R.blocks(list(range(min(14,len(nums)))),lambda i:len(nums[i]['ids']),2300,rng):
        loss,raw=N.observed_loss(net,nums,ix,v,return_raw=True)
        gg=torch.autograd.grad(loss,list(v.values()));vals.extend(raw.cpu().tolist())
        mags=[max(m,float(x.norm())) for m,x in zip(mags,gg)]
    info['disputed_number']=[round(x,7) for x in mags]
    observed_diag=dict(n=len(vals),old_hard_clipped=sum(e>=8 for e in vals),max_nll=max(vals))
    observed_diag['parser']='exclude ISO dates, incomplete/grouped integers; explicit floor, remainder, LCM and GCD'
    (w/'contrast/disputed_loss_check.json').write_text(json.dumps(observed_diag))
    assert all(math.isfinite(n) and n>0 for ls in info.values() for n in ls),info
    (w/'contrast/decision_gradient_check.json').write_text(json.dumps(info,indent=2))
    return info
