import argparse,json
from pathlib import Path
from safetensors.torch import load_file,save_file
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
state=load_file(str(a.base/'model.safetensors'))
fit=load_file(str(a.fit))
cfg=json.loads((a.base/'config.json').read_text())
# The trainer starts with an exact neutral correction. If no trained
# candidate beats it on held-out prompts, skip all feedback work at rollout.
if any(v.count_nonzero().item() for v in fit.values()):
 state.update({'student.echo.'+k:v.bfloat16() for k,v in fit.items()})
 cfg['text_config']['mtp_echo_memory']=True
a.out.mkdir(exist_ok=True,parents=True);save_file(state,str(a.out/'model.safetensors'),metadata={'format':'pt'});(a.out/'config.json').write_text(json.dumps(cfg))
