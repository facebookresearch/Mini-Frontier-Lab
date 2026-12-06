"""Assemble a self-contained frozen MTP/continuation checkpoint."""
import argparse,json,math,torch
from pathlib import Path
from safetensors.torch import load_file, save_file
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('run');p.add_argument('dst',type=Path)
    p.add_argument('--blend',type=Path)
    p.add_argument('--temperature',type=Path);p.add_argument('--confidence',type=Path)
    p.add_argument('--native-head',type=Path)
    p.add_argument('--readout',type=Path)
    p.add_argument('--lexical',type=Path)
    p.add_argument('--recall',type=Path)
    p.add_argument('--semcopy',type=Path)
    p.add_argument('--root-scale',type=float,default=1.)
    a=p.parse_args();src=a.work/'ckpt/vocab';student=a.work/'runs'/a.run
    state=load_file(src/'model.safetensors')
    fitted=load_file(student/'student.safetensors')
    if a.blend:
        from blend import blend
        rule=json.loads(a.blend.read_text());parent=rule['parent']
        assert parent=={'rich':'main','boundary':'rich'}[a.run]
        fitted=blend(fitted,load_file(a.work/'runs'/parent/'student.safetensors'),rule['alpha'],rule['gain'])
    state.update({'student.'+k:v for k,v in fitted.items()})
    if a.root_scale!=1.:
        # Shrink the learned first-token correction towards the pretrained MTP.
        # Only proposal weights are edited; the source training run is retained.
        g,t,d=[state['student.'+key].clone() for key in ('first_gain','first_temp','ptr_depth')]
        state['student.first_gain']=(g.float()*a.root_scale).bfloat16()
        state['student.first_temp']=(1.+(t.float()-1.)*a.root_scale).bfloat16()
        d[0]+=math.log(max(a.root_scale,1.e-38));state['student.ptr_depth']=d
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
    if a.readout:
        if a.native_head or a.confidence:raise ValueError("independently calibrated readouts must not be stacked")
        patch=load_file(str(a.readout));power=float(patch['power'])
        for name,akey,bkey in (('student.head.weight','A','B'),('draft_head.weight','An','Bn')):
            old=state[name];A=patch[akey].float();B=patch[bkey].float()
            merged=torch.empty_like(old)
            for i in range(0,len(B),256):
                merged[i:i+256]=(old[i:i+256].float()+power*(B[i:i+256]@A)).to(old.dtype)
            state[name]=merged
        for g in range(3):
            key='Db'+str(g)
            if key in patch:
                name=f'student.deltas.{g}.head.out_proj.weight'
                state[name]=(state[name].float()+power*patch[key].float()).to(state[name].dtype)
    if a.native_head:
        # The loss was fitted against the actual frozen student's root
        # correction, copy mixture and (if used) past-branch prior.
        # Folding into its private vocabulary head adds no inference work.
        f=load_file(str(a.native_head));A=f['A'].float();B=f['B'].float();scale=float(f['scale'])
        old=state['draft_head.weight'];merged=torch.empty_like(old)
        for i in range(0,len(B),256):
            merged[i:i+256]=(old[i:i+256].float()+scale*(B[i:i+256]@A)).to(old.dtype)
        state['draft_head.weight']=merged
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
    if a.semcopy:
        f=load_file(str(a.semcopy))
        state['student.semantic_copy']=torch.cat((f['params'],f['scale'].expand(8,1).bfloat16()),1).contiguous()
        cfg['text_config']['mtp_semantic_copy']=True
    if a.recall:
        f=load_file(str(a.recall))
        state['student.recall_params']=torch.cat((f['params'],f['scale'].expand(len(f['params']),1)),1).bfloat16().contiguous()
        cfg['text_config']['mtp_prediction_memory']=True
    if a.lexical:
        f=load_file(str(a.lexical));r=f['read.weight'].shape[1]
        assert set(f)=={'from_state.weight','from_native.weight','read.weight','bias'}
        cfg['text_config']['mtp_lexical_width']=r
        state.update({'student.lexical.'+k:x for k,x in f.items()})
    if a.confidence:
        cal=load_file(str(a.confidence))
        assert set(cal)=={'project.weight','bias'}
        state.update({'student.calibration.'+k:x for k,x in cal.items()})
        cfg['text_config']['mtp_gap_calibration']=True
    a.dst.mkdir(exist_ok=True,parents=True)
    (a.dst/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    temp=a.dst/'model.tmp'
    save_file(state,str(temp),metadata={'format':'pt'});temp.replace(a.dst/'model.safetensors')
    print(a.dst,(a.dst/'model.safetensors').stat().st_size,flush=True)
if __name__=='__main__':main()
