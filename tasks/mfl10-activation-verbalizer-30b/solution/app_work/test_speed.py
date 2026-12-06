import sys, time, json, torch
sys.path.insert(0,'/app/work')
from common import *
from safetensors.torch import load_file
dev=torch.device('cuda',0); torch.cuda.set_device(dev)
tok=load_tokenizer(); contract=load_contract(CONTRACT_PATH)
model=load_model(dev)
add_lora(model,16,16); load_adapters(model, load_file(str(WS/'start/av/adapter.safetensors')))
inj=Injection(model, contract)
rows=[r for r in read_rows() if r['split']=='dev'][:256]
acts=load_cached_acts()
V=torch.stack([acts[r['id']] for r in rows])
for bs in [128, 256]:
    torch.cuda.synchronize(); t1=time.time(); outs=av_generate(model, inj, contract, V[:bs], batch=bs, do_sample=True, temperature=1.0, top_p=0.95, top_k=64); torch.cuda.synchronize()
    print('gen', bs, time.time()-t1, 'mean len', sum(map(len,outs))/len(outs), 'max', max(map(len,outs)), flush=True)
print(torch.cuda.max_memory_allocated()/1e9)
