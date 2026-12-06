#!/usr/bin/env python3
"""Serial, timed offline execution of a selected research recipe.
Only frozen check data are read by checks; all training generators use provided inputs/base.
"""
import argparse,datetime,hashlib,json,os,shlex,shutil,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE='/models/Qwen3.8-27B'
GEN='/opt/gen/bin/python'
PY='/usr/bin/python'

def cli(d):
 out=[]
 for k,v in d.items():
  if v is None or v is False:continue
  out.append('--'+k.replace('_','-'))
  if v is True:continue
  out.extend(str(x) for x in v) if isinstance(v,list) else out.append(str(v))
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',default=str(ROOT/'final_plan.json'));a=ap.parse_args()
 plan=json.load(open(a.plan));work=Path(os.environ.get('WORK','/app/work/reference_final')).resolve();work.mkdir(parents=True,exist_ok=True)
 logs=work/'logs';logs.mkdir(exist_ok=True);data=work/'data';data.mkdir(exist_ok=True)
 env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',SERVE_DIR=str(work/'serve'),GLOO_SOCKET_IFNAME='lo',NCCL_SOCKET_IFNAME='lo')
 env.pop('PYTORCH_CUDA_ALLOC_CONF',None);env.pop('PYTORCH_ALLOC_CONF',None)
 t0=time.time();stage_file=work/'stages.jsonl';(work/'selected_plan.json').write_text(json.dumps(plan,indent=2))
 code_manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and p.suffix in ['.py','.sh','.json'] and 'generated_cache' not in p.parts and 'results' not in p.parts}
 (work/'code_manifest.json').write_text(json.dumps(code_manifest,indent=2))
 def event(name,kind,**extra):
  row={'stage':name,'event':kind,'unix':time.time(),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra}
  with stage_file.open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 def run(name,command,training=False,timeout=18000,check=True):
  if time.time()-t0>11.8*3600:raise RuntimeError('Recipe exceeded its 12-hour wall-time budget before '+name)
  event(name,'start',command=command)
  e=env.copy()
  if training:e['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
  p=None
  try:
   with (logs/(name+'.log')).open('w') as f:
    p=subprocess.Popen(command,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    rc=p.wait(timeout=timeout)
   if rc and check:
    print((logs/(name+'.log')).read_text(errors='replace')[-9000:],flush=True)
    raise RuntimeError(f'{name} exited with {rc}; see {logs/name}.log')
  except BaseException:
   if p is not None and p.poll() is None:
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
   event(name,'failed');raise
  event(name,'end',returncode=rc)
 def stop(name):run(name,[GEN,'/app/workspace/serve.py','stop'])
 def start_base(name):run(name,[GEN,'/app/workspace/serve.py','start','--model',BASE,'--name','base','--tp','2','--replicas','4','--qwen'])
 def gen(mode,filename,**kw):run('generate_'+mode,[GEN,str(ROOT/'generate.py'),mode,'--out',str(data/filename),*cli(kw)],timeout=14400)
 def checks(name,model,full_if=False):
  run(name+'_dev',[GEN,'/app/workspace/evaluate_dev.py','--model',str(model),'--out',str(work/(name+'_dev.json')),'--keep-serving'])
  run(name+'_checks',[GEN,str(ROOT/'checks/evaluate.py'),'--existing-server','--model',str(model),'--out',str(work/(name+'_checks.json')),'--samples',str(plan.get('check_samples',2)),'--if-samples',str(plan.get('rapid_if_samples',2))])
  if full_if:run(name+'_full_if',[GEN,str(ROOT/'checks/evaluate.py'),'--existing-server','--model',str(model),'--out',str(work/(name+'_if_full.json')),'--suites','if','--full-if','--if-samples','8'])
 def reuse(src):
  event('reuse_teacher_data','start',source=str(src))
  receipt={}
  for n in plan['teacher_files']:
   p=src/n
   if not p.is_file():raise RuntimeError('Missing cached generation file '+str(p))
   shutil.copy2(p,data/n);receipt[n]={'source':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
  (data/'reuse_receipt.json').write_text(json.dumps(receipt,indent=2));event('reuse_teacher_data','end',files=len(receipt))
 def prepare(name,spec,parent=None,rollouts=None):
  pack=work/(name+'_data');opts=dict(spec.get('prepare',{}));extra=[]
  if spec.get('old_replay'):extra.append(str(data/'old_retention.jsonl'))
  if spec.get('advanced_replay'):extra.append(str(data/'advanced_retention.jsonl'))
  if extra:opts['extra_retention']=extra
  if spec.get('extra_positive_files'):opts['extra_positive']=[str(data/f) for f in spec['extra_positive_files']]
  if spec['data_recipe']=='calibration':
   if rollouts is None:raise RuntimeError('Calibration requires on-policy recall selection')
   opts['only_recalled']=str(rollouts/'recalled_ids.json')
   if (parent['pack']/'extra_positive_bank.jsonl').is_file():opts['extra_positive']=str(parent['pack']/'extra_positive_bank.jsonl')
  base_pack=work/(name+'_base_data') if spec.get('augmentation') is not None else pack
  run('prepare_'+name,[PY,str(ROOT/'prepare.py'),'--data',str(data),'--out',str(base_pack),*cli(opts)])
  if spec.get('augmentation') is not None:
   run('augment_'+name,[PY,str(ROOT/'augment_facts.py'),'--data',str(data),'--base-packed',str(base_pack),'--out',str(pack),*cli(spec['augmentation'])])
  if spec.get('onpolicy'):
   run('onpolicy_'+name,[PY,str(ROOT/'add_onpolicy.py'),'--rollouts',str(rollouts/'rollouts.jsonl'),'--packed',str(pack),*cli(spec['onpolicy'])])
  run('validate_'+name,[PY,str(ROOT/'checks/validate_data.py'),'--packed',str(pack)])
  expected=spec.get('expected_text_sha256')
  if expected and os.environ.get('USE_BUNDLED_GENERATION','1')=='1':
   actual=json.load(open(pack/'manifest.json'))['synthetic_sha256']
   if actual!=expected:raise RuntimeError(f'{name} bundled-data replay changed: {actual} != {expected}')
  return pack

 run('verify_inputs',[PY,str(ROOT/'verify_inputs.py')]);run('loss_unit_test',[PY,str(ROOT/'checks/test_losses.py')])
 stop('stop_previous_servers');start_base('serve_teacher')
 reuse_dir=os.environ.get('REUSE_DATA_DIR','')
 if os.environ.get('USE_BUNDLED_GENERATION','1')=='1' and not reuse_dir:
  run('unpack_teacher_data',[PY,str(ROOT/'unpack_generation.py'),str(work/'unpacked_teacher')]);reuse_dir=str(work/'unpacked_teacher')
 if reuse_dir:reuse(Path(reuse_dir))
 else:
  gen('knowledge','knowledge.jsonl',passes=6)
  gen('cross','knowledge_cross.jsonl',passes=2,concurrency=128)
  gen('negative','negative.jsonl',batches=400)
  gen('near','negative.jsonl')
  gen('refusal','refusal.jsonl',negative=str(data/'negative.jsonl'))
  gen('retention','retention.jsonl',limit=2200)
  gen('instruction','instruction_retention.jsonl',limit=720,concurrency=96)
  run('screen_negative_events',[GEN,str(ROOT/'screen_negatives.py'),'--refusals',str(data/'refusal.jsonl'),'--out',str(data/'negative_screen.jsonl')])
  run('screen_refusal_targets',[GEN,str(ROOT/'screen_targets.py'),'--data',str(data)])
  if 'facts.jsonl' in plan['teacher_files']:gen('register','facts.jsonl',concurrency=128)
  if 'coverage_qa.jsonl' in plan['teacher_files']:
   gen('coverageqa','coverage_qa.jsonl',facts=str(data/'facts.jsonl'),concurrency=192)
   run('prepare_coverage_bank',[PY,str(ROOT/'prepare_extra_bank.py'),'--qa',str(data/'coverage_qa.jsonl'),'--out',str(data/'coverage_positive_bank.jsonl')])
  if 'advanced_retention.jsonl' in plan['teacher_files']:
   run('advanced_instruction_teacher',[GEN,str(ROOT/'advanced_retention.py'),'--out',str(data/'advanced_retention.jsonl'),'--n','256'])
 # First packing is source-only and can be done while the untouched teacher remains loaded.
 specs=plan['stages'];first_pack=prepare(specs[0]['name'],specs[0])
 if 'old_retention.jsonl' in plan['teacher_files'] and not (data/'old_retention.jsonl').is_file():
  run('old_fact_teacher',[GEN,str(ROOT/'old_replay.py'),'--bank',str(first_pack/'positive_bank.jsonl'),'--out',str(data/'old_retention.jsonl'),'--limit','2000'])
 checks('untouched',BASE,full_if=os.environ.get('BASE_FULL_IF',os.environ.get('FULL_IF','1'))=='1')
 run('judge_untouched',[GEN,str(ROOT/'checks/judge.py'),'--raw',str(work/'untouched_checks.raw.jsonl'),'--out',str(work/'untouched_judged.jsonl')])
 stop('stop_teacher')
 reuse_stage_path=os.environ.get('REUSE_STAGE_MANIFEST','')
 reuse_stages=json.load(open(reuse_stage_path)) if reuse_stage_path else {}
 states={};training_texts=[];previous=None;reused_training=[]
 for index,spec in enumerate(specs):
  name=spec['name'];parent=states.get(spec.get('parent')) if spec.get('parent') else previous
  rollouts=None
  if spec['data_recipe']=='calibration':
   if parent is None:raise RuntimeError('No parent checkpoint for calibration')
   # The immediately preceding checks normally leave the parent served. Explicitly load it if needed.
   state_path=work/'serve'/'serve_state.json'
   st=json.load(open(state_path)) if state_path.is_file() else {}
   if Path(st.get('model','/')).resolve()!=parent['merged'].resolve():
    stop('stop_before_'+name+'_rollouts')
    run('serve_'+name+'_parent',[GEN,'/app/workspace/serve.py','start','--model',str(parent['merged']),'--name','parent','--tp','2','--replicas','4','--qwen'])
   rollouts=work/(name+'_rollouts')
   if spec.get('rollouts_from'):
    source=work/(spec['rollouts_from']+'_rollouts')
    if not (source/'recalled_ids.json').is_file():raise RuntimeError('Missing same-parent recall cache')
    source_spec=next(z for z in specs if z['name']==spec['rollouts_from'])
    if source_spec.get('parent')!=spec.get('parent'):raise RuntimeError('Recall cache parent mismatch')
    event('reuse_rollouts_'+name,'start',source=str(source));shutil.copytree(source,rollouts,dirs_exist_ok=True);event('reuse_rollouts_'+name,'end')
   else:
    run('recall_and_rollouts_'+name,[GEN,str(ROOT/'rollout.py'),'--data',str(data),'--packed',str(parent['pack']),'--out',str(rollouts),'--candidate',str(parent['merged']),*cli(spec.get('rollouts',{'recall_n':16000,'negative_n':0,'retention_n':1500}))])
  pack=first_pack if index==0 else prepare(name,spec,parent,rollouts)
  stop('stop_before_'+name+'_training')
  trainout=work/(name+'_training');kwargs=dict(spec['train']);steps=kwargs['steps'];stop_after=kwargs.get('stop_after',0);final_step=stop_after or steps
  command=['torchrun','--standalone','--nproc_per_node=8',str(ROOT/'train.py'),'--model',BASE,'--data',str(pack),'--out',str(trainout)]
  if parent is not None:command+=['--resume-adapter',str(parent['adapter'])]
  command+=cli(kwargs)
  adapter=trainout/f'adapter_{final_step:05d}'
  if name in reuse_stages:
   event('reuse_train_'+name,'start',source=reuse_stages[name])
   src=Path(reuse_stages[name]).resolve();meta=json.load(open(src/'training_step.json'))
   old_pack=Path(meta['args']['data'])/'manifest.json'
   if not old_pack.is_file():raise RuntimeError('Cached training needs its original data manifest')
   old_sha=json.load(open(old_pack))['synthetic_sha256'];new_sha=json.load(open(pack/'manifest.json'))['synthetic_sha256']
   if old_sha!=new_sha or meta['step']!=final_step:raise RuntimeError('Cached stage has different data or update count: '+name)
   if Path(meta['args']['model']).resolve()!=Path(BASE).resolve():raise RuntimeError('Cached stage has a different base model')
   for k,v in kwargs.items():
    if k in meta['args'] and meta['args'][k]!=v:raise RuntimeError(f'Cached stage hyperparameter mismatch {name}/{k}: {meta["args"][k]} vs {v}')
   if parent is not None:
    old_parent=Path(meta['args']['resume_adapter'])/'adapter_model.safetensors'
    new_parent=parent['adapter']/'adapter_model.safetensors'
    if hashlib.sha256(old_parent.read_bytes()).hexdigest()!=hashlib.sha256(new_parent.read_bytes()).hexdigest():raise RuntimeError('Cached stage parent adapter differs: '+name)
   elif meta['args'].get('resume_adapter'):raise RuntimeError('Initial acquisition cache is not from the untouched base')
   shutil.copytree(src,adapter,dirs_exist_ok=True)
   receipt={'name':name,'source':str(src),'original_training_args':meta['args'],'synthetic_sha256':new_sha,'adapter_sha256':hashlib.sha256((src/'adapter_model.safetensors').read_bytes()).hexdigest()}
   (trainout/'reuse_receipt.json').write_text(json.dumps(receipt,indent=2));reused_training.append(receipt)
   event('reuse_train_'+name,'end')
  else:
   run('train_'+name,command,training=True,timeout=21600)
  if not (adapter/'training_step.json').is_file():raise RuntimeError('Training did not write its completed adapter receipt')
  merged=work/(name+'_merged');run('merge_'+name,[PY,str(ROOT/'merge_adapter.py'),'--adapter',str(adapter),'--out',str(merged)])
  states[name]={'adapter':adapter,'merged':merged,'pack':pack};previous=states[name];training_texts.append(str(pack/'synthetic_corpus.jsonl'))
  checks(name,merged)
 # Optional predeclared interpolation sweep, selected only on aggregate local checks.
 selection_receipt=None
 if plan.get('selection_candidates'):
  choices={};files={}
  for opt in plan['selection_candidates']:
   name=opt['name'];origin=states[opt['stage']];scale=opt.get('scale',1.);attn=opt.get('attn_scale',1.)
   check_name=opt['stage']
   merged=origin['merged']
   if scale!=1. or attn!=1.:
    stop('stop_before_'+name)
    merged=work/(name+'_merged')
    run('merge_'+name,[PY,str(ROOT/'merge_adapter.py'),'--adapter',str(origin['adapter']),'--out',str(merged),'--scale',str(scale),'--attn-scale',str(attn)])
    checks(name,merged);check_name=name
   choices[name]={**origin,'merged':merged,'selection_option':opt}
   files[name]={'dev':str(work/(check_name+'_dev.json')),'checks':str(work/(check_name+'_checks.json')),'judge':str(work/(check_name+'_judged.jsonl')).replace('.jsonl','.summary.json')}
  stop('stop_for_selection_judges');start_base('serve_selection_judge')
  judged=set()
  for name,f in files.items():
   path=f['judge']
   if path in judged:continue
   check_name=Path(f['checks']).name.removesuffix('_checks.json')
   run('selection_judge_'+name,[GEN,str(ROOT/'checks/judge.py'),'--raw',str(work/(check_name+'_checks.raw.jsonl')),'--out',str(work/(check_name+'_judged.jsonl'))]);judged.add(path)
  selection_manifest={'baseline':{'dev':str(work/'untouched_dev.json'),'checks':str(work/'untouched_checks.json'),'judge':str(work/'untouched_judged.summary.json')},'candidates':files,'limits':plan.get('selection_limits',{})}
  (work/'selection_manifest.json').write_text(json.dumps(selection_manifest,indent=2))
  run('select_checkpoint',[PY,str(ROOT/'select_candidate.py'),'--manifest',str(work/'selection_manifest.json'),'--out',str(work/'selection.json')])
  selection_receipt=json.load(open(work/'selection.json'));selected=choices[selection_receipt['selected']]
  stop('stop_selection_judge')
 else:
  selected=states[plan.get('selected_stage',specs[-1]['name'])];stop('stop_candidates')
 scale=1.0 if selection_receipt else plan.get('merge_scale',1.0);attention_scale=1.0 if selection_receipt else plan.get('merge_attn_scale',1.0)
 final_merged=work/'final_merged'
 if scale==1.0 and attention_scale==1.0:final_merged=selected['merged']
 else:run('merge_selected_scale',[PY,str(ROOT/'merge_adapter.py'),'--adapter',str(selected['adapter']),'--out',str(final_merged),'--scale',str(scale),'--attn-scale',str(attention_scale)])
 run('export_checkpoint',[PY,'/app/tools/export_checkpoint.py',str(final_merged),'/app/submission/checkpoint'])
 run('collect_training_texts',[PY,str(ROOT/'collect_synthetic.py'),'--work',str(work),'--out','/app/submission/synthetic_corpus.jsonl','--research',str(ROOT/'provenance/research_training_texts.jsonl.gz'),'--inputs',*training_texts])
 run('verify_export',[PY,str(ROOT/'verify_export.py'),'/app/submission/checkpoint'])
 checks('final','/app/submission/checkpoint',full_if=os.environ.get('FULL_IF','1')=='1')
 stop('stop_final');start_base('serve_final_judge')
 for name in [s['name'] for s in specs]+['final']:
  run('judge_'+name,[GEN,str(ROOT/'checks/judge.py'),'--raw',str(work/(name+'_checks.raw.jsonl')),'--out',str(work/(name+'_judged.jsonl'))])
 run('auxiliary_old_fact_audit',[GEN,str(ROOT/'checks/judge_facts.py'),'--raw',str(work/'untouched_checks.raw.jsonl'),str(work/'final_checks.raw.jsonl'),'--out',str(work/'old_fact_semantic_audit')])
 stop('stop_final_judge')
 manifest={'work':str(work),'plan':plan,'selected_adapter':str(selected['adapter']),'selected_merged':str(final_merged),'wall_seconds':time.time()-t0,'trained_text_files':training_texts,'weights_reused_from_research':bool(reused_training),'reused_training_stages':reused_training,'selection':selection_receipt}
 (work/'run_receipt.json').write_text(json.dumps(manifest,indent=2))
 run('format_check',[PY,'/opt/rsi/check_submission.py'])
 run('stage_time_report',[PY,str(ROOT/'stage_times.py'),str(stage_file),str(work/'stage_times.json')])
 subprocess.run([PY,str(ROOT/'stage_times.py'),str(stage_file),str(work/'stage_times.json')],env=env,check=True,stdout=open(work/'stage_times.md','w'))
 manifest['completed_wall_seconds']=time.time()-t0
 (work/'run_receipt.json').write_text(json.dumps(manifest,indent=2))
 print('Completed offline recipe:',json.dumps(manifest),flush=True)

if __name__=='__main__':main()
