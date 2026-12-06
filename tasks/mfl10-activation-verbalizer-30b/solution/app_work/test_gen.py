import sys, time, json, torch
sys.path.insert(0,'/app/work')
from common import *
from safetensors.torch import load_file
t0=time.time()
dev=torch.device('cuda',0); torch.cuda.set_device(dev)
tok=load_tokenizer(); contract=load_contract(CONTRACT_PATH); build_prompt(tok, CONTRACT_PATH)
model=load_model(dev); print('loaded', time.time()-t0, flush=True)
add_lora(model,16,16); load_adapters(model, load_file(str(WS/'start/av/adapter.safetensors')))
inj=Injection(model, contract)
rows=[r for r in read_rows() if r['split']=='dev'][:32]
acts=load_cached_acts()
V=torch.stack([acts[r['id']] for r in rows])
for bs in [32]:
    t1=time.time(); outs=av_generate(model, inj, contract, V, batch=bs); torch.cuda.synchronize(); print('gen', bs, time.time()-t1, flush=True)
for r,o in list(zip(rows,outs))[:12]:
    print('=== TITLE:', r['provenance']['title']); print('TAIL:', repr(r['context'][-300:]))
    print('TEACHER:', r['summary']); print('AV:', tok.decode(o)); print()
print('lens', [len(o) for o in outs])
