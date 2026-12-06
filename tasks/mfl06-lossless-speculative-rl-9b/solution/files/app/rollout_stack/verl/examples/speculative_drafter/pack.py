"""Assemble a self-contained frozen MTP/continuation checkpoint."""
import argparse,json,torch
from pathlib import Path
from safetensors.torch import load_file, save_file
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('run');p.add_argument('dst',type=Path)
    p.add_argument('--temperature',type=Path)
    a=p.parse_args();src=a.work/'ckpt/vocab';student=a.work/'runs'/a.run
    state=load_file(src/'model.safetensors')
    fitted=load_file(student/'student.safetensors')
    state.update({'student.'+k:v for k,v in fitted.items()})
    cfg=json.loads((src/'config.json').read_text())
    cfg['text_config'].update(json.loads((student/'arch.json').read_text())['config'])
    if cfg['text_config'].pop('mtp_build_native_rank',0):
        # The update touches only the native MTP proposal. It has no effect on
        # MTP's cached keys or values, which precede this positionwise MLP.
        B=state.pop('student.native_adapter.weight').float()
        del state['student.native_gain']
        A=load_file(str(a.work/'ckpt/native_basis.safetensors'))['basis'].float()
        name='mtp.layers.0.mlp.down_proj.weight';old=state[name]
        merged=torch.empty_like(old)
        for i in range(0,len(B),256):
            merged[i:i+256]=(old[i:i+256].float()+B[i:i+256]@A).to(old.dtype)
        state[name]=merged
    if a.temperature:
        learned=json.loads(a.temperature.read_text())
        vals=torch.ones_like(state['student.ptr_depth'])
        sc=torch.tensor(learned['scales']);vals[:len(sc)]=sc.to(vals.dtype)
        state['student.proposal_scale']=vals
        bias=state['student.ptr_depth'].clone()
        b=torch.tensor(learned['bias'])
        bias[:len(b)]=(bias[:len(b)].float()+b).to(bias.dtype)
        state['student.ptr_depth']=bias
        cfg['text_config']['mtp_calibrated_scale']=True
    a.dst.mkdir(exist_ok=True,parents=True)
    (a.dst/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    temp=a.dst/'model.tmp'
    save_file(state,str(temp),metadata={'format':'pt'});temp.replace(a.dst/'model.safetensors')
    print(a.dst,(a.dst/'model.safetensors').stat().st_size,flush=True)
if __name__=='__main__':main()
