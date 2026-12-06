"""Extract unit-normalized layer-25 activations at sampled positions for all public docs. torchrun 8 procs."""
import sys, os, json, random, time, torch
sys.path.insert(0,'/app/work')
from common import *
from safetensors.torch import save_file
rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE'])
dev=torch.device('cuda', int(os.environ['LOCAL_RANK'])); torch.cuda.set_device(dev)
tok=load_tokenizer()
docs=[json.loads(l) for l in open(WS/'public/selected_documents.jsonl')]
docs.sort(key=lambda d: d['id'])
mine=docs[rank::world]
model=load_model(dev)
class Captured(Exception): pass
target=[]
def capture(m,i,o):
    target.append(o.detach()); raise Captured()
h=model.model.language_model.layers[SUBJECT_LAYER].register_forward_hook(capture)
def ok_pos(ids, p):
    s=tok.decode(ids[1:p+1]); return '�' not in s[-3:]
out_v=[]; out_meta=[]
t0=time.time()
B=8
for s in range(0,len(mine),B):
    chunk=mine[s:s+B]
    ids=torch.tensor([d['context_ids'] for d in chunk], device=dev)
    target.clear()
    with torch.no_grad():
        try: model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except Captured: pass
    H=target[0].float(); H=H/H.norm(dim=-1,keepdim=True).clamp_min(1e-9)
    for j,d in enumerate(chunk):
        rng=random.Random(d['id'])
        cands=[rng.randint(1,32), rng.randint(33,128), rng.randint(129,512), rng.randint(513,1022), rng.randint(1,1022), rng.randint(1,1022), 1023]
        seen=set()
        for p in cands:
            # move to a nearby position whose decoded prefix ends cleanly
            q=p
            while q<1023 and not ok_pos(d['context_ids'], q): q+=1
            if q in seen: continue
            seen.add(q)
            out_v.append(H[j,q].cpu()); out_meta.append({'id':d['id'],'pos':q,'split':d['split']})
    if rank==0 and s%200==0: print(s, time.time()-t0, flush=True)
h.remove()
Path('/app/work/acts').mkdir(exist_ok=True, parents=True)
save_file({'v':torch.stack(out_v)}, f'/app/work/acts/pos_rank{rank}.safetensors')
json.dump(out_meta, open(f'/app/work/acts/pos_rank{rank}.json','w'))
print('done', rank, len(out_meta), time.time()-t0, flush=True)
