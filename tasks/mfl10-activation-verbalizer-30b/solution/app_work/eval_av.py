"""Evaluate an AV adapter on dev activations with an AR reader. Run with torchrun (one process per GPU)."""
import sys, os, time, json, argparse, torch
sys.path.insert(0,'/app/work')
from common import *
from safetensors.torch import load_file
p=argparse.ArgumentParser()
p.add_argument('--av', default=str(WS/'start/av/adapter.safetensors'))
p.add_argument('--ar', default=str(WS/'start/ar/adapter.safetensors'))
p.add_argument('--split', default='dev'); p.add_argument('--n', type=int, default=0)
p.add_argument('--out', required=True); p.add_argument('--sample', action='store_true')
p.add_argument('--merged', action='store_true', help='simulate grader bf16 merge')
p.add_argument('--batch', type=int, default=128)
args=p.parse_args()
rank=int(os.environ.get('RANK',0)); world=int(os.environ.get('WORLD_SIZE',1))
dev=torch.device('cuda', int(os.environ.get('LOCAL_RANK',0))); torch.cuda.set_device(dev)
tok=load_tokenizer(); contract=load_contract(CONTRACT_PATH)
model=load_model(dev)
reader=build_ar(model, args.ar)
r_, a_ = adapter_meta(args.av) if args.av!='none' else (16,16)
add_lora(model, r_, a_)
if args.av!='none': load_adapters(model, load_file(args.av))
if args.merged:
    for m in model.modules():
        if isinstance(m, LoRALinear): m.merge_for_validation=True
inj=Injection(model, contract)
rows=[r for r in read_rows() if r['split']==args.split]
if args.n: rows=rows[:args.n]
mine=rows[rank::world]
acts=load_cached_acts()
V=torch.stack([acts[r['id']] for r in mine])
t0=time.time()
outs=av_generate(model, inj, contract, V, batch=args.batch, do_sample=args.sample, temperature=1.0, top_p=0.95, top_k=64)
tg=time.time()-t0
pa=ar_predict(reader, outs); pt=ar_predict(reader, [r['summary_ids'] for r in mine])
res=[{'id':r['id'],'expl':tok.decode(o),'n_tok':len(o),'pred_av':a.tolist(),'pred_teacher':t.tolist()} for r,o,a,t in zip(mine,outs,pa,pt)]
Path(args.out).mkdir(parents=True, exist_ok=True)
torch.save({'ids':[r['id'] for r in mine],'expl':[tok.decode(o) for o in outs],'tokens':outs,'pred_av':pa,'pred_teacher':pt,'target':V}, f'{args.out}/rank{rank}.pt')
print(json.dumps({'rank':rank,'n':len(mine),'gen_s':tg}), flush=True)
