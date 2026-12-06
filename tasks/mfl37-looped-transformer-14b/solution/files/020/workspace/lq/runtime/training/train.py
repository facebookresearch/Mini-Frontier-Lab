#!/usr/bin/env python3
"""Original full-parameter Qwen trainer for the packaged adaptive-depth tasks.

Run inside the owned GPU environment with torchrun. This script neither creates
resources nor fetches models/data. It never reads grader test material.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'model'))
CONTROL_GROUP=None


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model',required=True)
    p.add_argument('--model-id',required=True)
    p.add_argument('--model-revision',required=True)
    p.add_argument('--base-manifest',required=True)
    p.add_argument('--base-manifest-sha256',required=True)
    p.add_argument('--view-manifest',required=True)
    p.add_argument('--view-sha256',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--loop',choices=('off','on'),default='off')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--global-batch-size',type=int,default=128)
    p.add_argument('--microbatch-size',type=int,default=1)
    p.add_argument('--learning-rate',type=float,default=4e-5)
    p.add_argument('--warmup-ratio',type=float,default=.05)
    p.add_argument('--weight-decay',type=float,default=0.)
    p.add_argument('--beta1',type=float,default=.9)
    p.add_argument('--beta2',type=float,default=.95)
    p.add_argument('--epsilon',type=float,default=1e-8)
    p.add_argument('--max-grad-norm',type=float,default=1.)
    p.add_argument('--seed',type=int,default=6106)
    p.add_argument('--shallow-every',type=int,default=4)
    p.add_argument('--halt-weight',type=float,default=.05)
    p.add_argument('--halt-gain',type=float,default=.01)
    p.add_argument('--ce-chunk',type=int,default=128)
    p.add_argument('--attention-implementation',choices=('sdpa','flash_attention_2'),default='sdpa')
    p.add_argument('--checkpoint-mode',choices=('full','weights'),default='full')
    p.add_argument('--save-every-steps',type=int,default=0)
    p.add_argument('--resume')
    p.add_argument('--resume-sha256')
    p.add_argument('--deadline',type=float,required=True,help='Absolute Unix payload/export deadline; never reset on resume')
    p.add_argument('--start-time',type=float,help='Original task clock start; inherited on resume')
    p.add_argument('--save-reserve-seconds',type=float,default=900.)
    p.add_argument('--max-steps',type=int)
    p.add_argument('--feasibility',action='store_true',help='Mechanics-only longest-row stress subset; artifact is not a Start/Twin result')
    p.add_argument('--feasibility-stress-context',action='store_true',help='Feasibility only: append attended repeats of real input tokens up to the view context; appended labels are ignored and never saved as pool data')
    p.add_argument('--skip-dev-nll',action='store_true')
    p.add_argument('--band-start',type=int,default=12)
    p.add_argument('--band-end',type=int,default=24)
    p.add_argument('--continue-bias',type=float,default=0.,help='Initial (and, with --halt-weight 0, permanent) continue-head bias')
    p.add_argument('--loop-threshold',type=float,default=0.)
    p.add_argument('--init-weights',help='Directory with a native HF safetensors export of an earlier checkpoint of THIS run family (weights-only restart)')
    p.add_argument('--start-epoch',type=int,default=0,help='Weights-only restart: number of already completed epochs')
    p.add_argument('--forced-fraction',type=float,default=0.,help='Extra budget-forcing rows per epoch, as a fraction of the admitted training rows')
    p.add_argument('--self-rows',default=None,help='JSONL of rehearsal rows sampled from this run\'s own checkpoint (ids, completion_start)')
    p.add_argument('--restart-warmup',type=int,default=0,help='Linear learning-rate ramp over this many updates after a weights-only restart (fresh Adam moments)')
    p.add_argument('--dev-rows',type=int,default=0,help='Limit dev-NLL rows (0 = all)')
    p.add_argument('--pack-tokens',type=int,default=0,help='Padded-token budget per packed microbatch (0 = stock one-row microbatches)')
    p.add_argument('--pack-rows',type=int,default=16)
    p.add_argument('--stop-epoch',type=int,default=0,help='Stop cleanly (after the epoch-end save) once this many epochs are complete (0 = run the full plan)')
    a=p.parse_args(argv)
    if a.epochs<1 or a.global_batch_size<1 or a.microbatch_size<1 or a.ce_chunk<1:
        p.error('Positive schedule dimensions required')
    if not 0<=a.warmup_ratio<1 or a.learning_rate<=0 or a.shallow_every<1:
        p.error('Invalid learning schedule')
    if a.max_steps is not None and a.max_steps<1: p.error('--max-steps must be positive')
    if a.save_every_steps<0: p.error('--save-every-steps must be nonnegative')
    if not all(math.isfinite(x) for x in (a.learning_rate,a.warmup_ratio,a.weight_decay,
            a.beta1,a.beta2,a.epsilon,a.max_grad_norm,a.halt_weight,a.halt_gain,a.deadline,a.save_reserve_seconds)):
        p.error('Nonfinite recipe or deadline value')
    if a.resume and a.checkpoint_mode!='full': p.error('Weights-only checkpoints cannot resume optimizer/RNG')
    if a.feasibility and a.max_steps is None: a.max_steps=2
    if a.feasibility_stress_context and not a.feasibility:p.error('Context stress is only allowed with --feasibility')
    if a.loop=='on' and a.feasibility and a.max_steps<2:
        p.error('Loop feasibility must include an actual deep update after its shallow update')
    return a


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp-{os.getpid()}')
    with tmp.open('w') as out:
        json.dump(value,out,sort_keys=True,indent=2,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())
    os.replace(tmp,path)


def source_hashes():
    files=list(HERE.glob('*.py'))+list((HERE.parent/'model'/'looped_qwen').glob('*.py'))
    return {str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def root_value(fn,dist):
    obj=[None]
    if dist.get_rank()==0:
        try: obj[0]={'ok':True,'value':fn()}
        except Exception as e: obj[0]={'ok':False,'error':f'{type(e).__name__}: {e}'}
    dist.broadcast_object_list(obj,src=0,group=CONTROL_GROUP)
    if not obj[0]['ok']: raise RuntimeError(obj[0]['error'])
    return obj[0]['value']


def report_best_effort(path, value, dist):
    """An optional progress write must not interrupt a healthy GPU payload."""
    if dist.get_rank()==0:
        try: atomic_json(path,value)
        except Exception as exc:
            print(f'Optional progress write failed ({path}): {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)


def stress_context_batch(batch, context_length):
    """Transient memory/throughput stress; appended tokens never gain labels.

    Repeated input IDs are created only inside the feasibility process and are
    never written into the training pool. Original causal completion loss is
    unchanged: the extra attended positions are strictly after the real row.
    """
    import torch
    result=dict(batch)
    source=batch['input_ids'];labels=batch['labels'];mask=batch['attention_mask']
    if source.shape[1]>context_length:raise ValueError('Stress context cannot truncate a row')
    ids=torch.empty((source.shape[0],context_length),dtype=source.dtype,device=source.device)
    targets=torch.full_like(ids,-100)
    for index in range(source.shape[0]):
        length=int(mask[index].sum())
        if length<1:raise ValueError('Stress source row has no attended input')
        ids[index]=source[index,:length].repeat(math.ceil(context_length/length))[:context_length]
        targets[index,:length]=labels[index,:length]
    result['input_ids']=ids;result['labels']=targets;result['attention_mask']=torch.ones_like(ids,dtype=mask.dtype)
    return result


def evaluate(model,view,*,mode,rank,world,device,pad,deadline):
    import torch
    import torch.distributed as dist
    from data import MicrobatchPlan,batch_for_rank
    sums=torch.zeros(2,device=device,dtype=torch.float64)
    was_training=model.training;model.eval()
    complete=True
    for offset in range(0,len(view.rows),world):
        proceed=root_value(lambda:time.time()+30<deadline,dist)
        if not proceed:
            complete=False;break
        index=offset+rank
        mb=MicrobatchPlan((index if index<len(view.rows) else None,),1)
        batch=batch_for_rank(view,mb,pad_token_id=pad,device=device)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            result=model(batch['input_ids'],batch['attention_mask'],batch['labels'],mode=mode)
        sums[0]+=result['nll_sum'].double();sums[1]+=result['supervised_tokens'].double()
    dist.all_reduce(sums)
    if was_training:model.train()
    return {'complete':complete,'nll_sum':sums[0].item(),'response_tokens':int(sums[1].item()),
            'nll':(sums[0]/sums[1]).item() if sums[1]>0 else None,'mode':mode,
            'scope':'Supplied dev-NLL split; not grader accuracy'}


def run(a):
    global CONTROL_GROUP
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
    from torch.distributed.tensor import DTensor
    from transformers import AutoConfig,AutoModelForCausalLM
    import transformers
    from data import load_view,epoch_batches,rank_microbatches,batch_for_rank,averaged_gradient_loss_scale,schedule_binding
    from control import TrainCursor,DeadlineClock,validate_cursor,cosine_learning_rate,stop_status
    from loading import verify_base_manifest,inspect_native_weights,stream_native_parameters
    from module import TrainingModule,training_mode
    from checkpoint import save_checkpoint,save_weights_checkpoint,load_checkpoint,set_control_group

    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if world!=8:raise RuntimeError('Production trainer requires torchrun with eight ranks on one node')
    if not torch.cuda.is_available():raise RuntimeError('GPU trainer must run in the owned GPU sandbox')
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=300))
    # Bulk model/checkpoint hashing is CPU I/O and can take longer than a
    # gradient-collective watchdog. Keep its coordination off NCCL. The owner
    # still enforces the absolute payload/node lifetime independently.
    io_seconds=a.deadline-time.time()
    if not 0<io_seconds<=12*3600:raise ValueError('Invalid remaining payload deadline')
    CONTROL_GROUP=dist.new_group(backend='gloo',timeout=datetime.timedelta(seconds=io_seconds))
    set_control_group(CONTROL_GROUP)
    hardware=[None]*world
    dist.all_gather_object(hardware,{'rank':rank,'name':torch.cuda.get_device_name(local),'bytes':torch.cuda.get_device_properties(local).total_memory})
    if any('H100' not in x['name'] for x in hardware):raise RuntimeError('This reference requires strict H100 hardware')
    if not transformers.__version__.startswith('5.19.'):
        raise RuntimeError('Reference runtime requires transformers 5.19.x; stage the pinned SFT library')
    torch.manual_seed(a.seed);torch.cuda.manual_seed(a.seed+rank);random.seed(a.seed+rank);np.random.seed(a.seed+rank)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_math_sdp(False)
    out=Path(a.output);root_value(lambda:out.mkdir(parents=True,exist_ok=True),dist)
    started=root_value(lambda:a.start_time or time.time(),dist)
    base_receipt=root_value(lambda:verify_base_manifest(a.base_model,a.base_manifest,a.base_manifest_sha256,
                                           model_id=a.model_id,revision=a.model_revision),dist)
    config=AutoConfig.from_pretrained(a.base_model,local_files_only=True)
    if config.model_type not in ('qwen3','qwen3_moe'):raise ValueError('Unsupported model class')
    config.use_cache=False
    view=load_view(a.view_manifest,a.view_sha256,split='train',expected_model_id=a.model_id,
                   expected_model_revision=a.model_revision,vocab_size=config.vocab_size,
                   allow_incomplete_pool=a.feasibility)
    dev=load_view(a.view_manifest,a.view_sha256,split='dev_nll',expected_model_id=a.model_id,
                  expected_model_revision=a.model_revision,vocab_size=config.vocab_size,
                  allow_incomplete_pool=a.feasibility)
    if a.feasibility:
        # Actual admitted teacher tokens only. Select long rows for a memory
        # stress test; these artifacts must never be described as the Start run.
        count=max(a.global_batch_size*(a.max_steps or 2),world)
        view=replace(view,rows=tuple(sorted(view.rows,key=lambda x:(-len(x.input_ids),x.row_id))[:count]))
    if a.forced_fraction>0:
        from forced import add_forced_rows
        view=add_forced_rows(view,fraction=a.forced_fraction,seed=a.seed)
    self_rows=None
    if a.self_rows:
        from selfrows import add_self_rows
        view,self_rows=add_self_rows(view,a.self_rows)
    if a.dev_rows>0:
        dev=replace(dev,rows=tuple(dev.rows[:a.dev_rows]))
    clock=DeadlineClock(start_epoch=started,end_epoch=a.deadline,reserve_seconds=a.save_reserve_seconds)
    mesh=init_device_mesh('cuda',(world,))
    with torch.device('meta'):
        native=AutoModelForCausalLM.from_config(config,attn_implementation=a.attention_implementation,
                                               torch_dtype=torch.float32)
        if a.loop=='on':
            from looped_qwen import LoopedQwen,LoopConfig
            wrapped=LoopedQwen(native,loop_config=LoopConfig(a.band_start,a.band_end,2,a.loop_threshold,a.continue_bias))
        else:wrapped=native
        trainer=TrainingModule(wrapped,loop=a.loop=='on',ce_chunk=a.ce_chunk,
                               halt_weight=a.halt_weight,halt_gain=a.halt_gain)
    weight_info=root_value(lambda:inspect_native_weights(a.base_model,native,hash_files=False),dist)
    # Non-reentrant activation recomputation is local to each native decoder
    # block; every rank chooses the same off/deep update mode.
    native.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
    for block in trainer.decoder_layers:
        fully_shard(block,mesh=mesh,mp_policy=policy,reshard_after_forward=True)
    fully_shard(trainer,mesh=mesh,mp_policy=policy,reshard_after_forward=False)
    trainer.to_empty(device=device)
    stream_native_parameters(a.init_weights or a.base_model,native,device=device,deadline=a.deadline)
    if a.loop=='on':wrapped.reset_loop_parameters()
    params=list(trainer.parameters())
    if any(not p.requires_grad for p in params):raise ValueError('Full-fine-tuning reference found frozen parameters')
    optimizer=torch.optim.AdamW(params,lr=a.learning_rate,betas=(a.beta1,a.beta2),eps=a.epsilon,
                                weight_decay=a.weight_decay,foreach=False)
    batch_count=math.ceil(len(view.rows)/a.global_batch_size)
    total_steps=batch_count*a.epochs
    warmup=min(total_steps-1,int(total_steps*a.warmup_ratio))
    recipe={'loop':a.loop,'epochs':a.epochs,'global_batch_size':a.global_batch_size,
        'microbatch_size':a.microbatch_size,'learning_rate':a.learning_rate,'warmup_ratio':a.warmup_ratio,
        'weight_decay':a.weight_decay,'betas':[a.beta1,a.beta2],'epsilon':a.epsilon,
        'max_grad_norm':a.max_grad_norm,'shallow_every':a.shallow_every,'halt_weight':a.halt_weight,
        'halt_gain':a.halt_gain,'attention_implementation':a.attention_implementation,
        'checkpoint_mode':a.checkpoint_mode,'seed':a.seed,'feasibility_only':a.feasibility}
    recipe['feasibility_stress_context']=a.feasibility_stress_context
    recipe.update({'band':[a.band_start,a.band_end],'continue_bias':a.continue_bias,'loop_threshold':a.loop_threshold,
        'init_weights':a.init_weights,'start_epoch':a.start_epoch,'forced_fraction':a.forced_fraction,
        'pack_tokens':a.pack_tokens,'pack_rows':a.pack_rows,'dev_rows':a.dev_rows,
        'train_rows_including_forced':len(view.rows),'self_rows':self_rows,'restart_warmup':a.restart_warmup,'stop_epoch':a.stop_epoch})
    binding={'schema':'looped-qwen/training-binding/v1','model_id':a.model_id,'model_revision':a.model_revision,
        'base_manifest_sha256':a.base_manifest_sha256,'view_sha256':a.view_sha256,
        'schedule':schedule_binding(view,seed=a.seed,global_batch_size=a.global_batch_size,epochs=a.epochs),
        'recipe':recipe,'code_sha256':source_hashes(),'world_size':world}
    cursor=TrainCursor();checkpoints=[];nll_history=[];observed_modes=set();best_checkpoint=None
    if a.resume:
        restored=load_checkpoint(a.resume,trainer,optimizer,binding,expected_manifest_sha256=a.resume_sha256)
        cursor=TrainCursor.from_dict(restored['progress']['cursor'])
        oldclock=restored['progress']['clock']
        if oldclock['end_epoch']!=a.deadline:raise ValueError('Resume cannot change the original deadline')
        clock=DeadlineClock(start_epoch=oldclock['start_epoch'],end_epoch=oldclock['end_epoch'],
                            reserve_seconds=max(oldclock['reserve_seconds'],a.save_reserve_seconds))
        clock.max_update_seconds=oldclock['max_update_seconds'];clock.max_save_seconds=oldclock['max_save_seconds']
        # The immutable checkpoint's progress was captured before that save;
        # recover its own measured I/O duration from hash-bound metadata.
        clock.observe_save(restored['checkpoint_elapsed_seconds'])
        observed_modes.update(restored['progress'].get('observed_modes',[]))
        prior_nll=restored['progress'].get('dev_nll')
        if prior_nll is not None:nll_history.append(prior_nll)
        best_checkpoint=restored['progress'].get('best_checkpoint')
        checkpoints.append({'path':str(a.resume),'manifest_sha256':restored['manifest_sha256'],
                            'progress':restored['progress'],'restored':True})
    if a.start_epoch and not a.resume:
        if not a.init_weights:raise ValueError('--start-epoch requires --init-weights')
        cursor=TrainCursor(epoch=a.start_epoch,batch_index=0,optimizer_steps=a.start_epoch*batch_count,
            seen_rows=a.start_epoch*len(view.rows),supervised_tokens=a.start_epoch*view.response_tokens,
            input_tokens=a.start_epoch*view.input_tokens)
    validate_cursor(cursor,row_count=len(view.rows),global_batch_size=a.global_batch_size,target_epochs=a.epochs)
    first_optimizer_step=cursor.optimizer_steps
    init={'binding':binding,'hardware':hardware,'base_parameters':weight_info['parameters'],
          'added_parameters':sum(p.numel() for p in params)-weight_info['parameters'],
          'initialization':'meta + block-FSDP local shards + per-parameter broadcast; FP32 master/Adam, BF16 compute',
          'root_reshard_after_forward':False,'blocks_reshard_after_forward':True,
          'checkpointing':'non-reentrant native decoder blocks','native_key_coverage_verified':True,
          'token_counts':{'train_input':view.input_tokens,'train_response':view.response_tokens,'dev_response':dev.response_tokens},
          'context_view':view.context_length,'maximum_actual_sequence_length':max(len(r.input_ids) for r in view.rows),
          'executed_stress_sequence_length':view.context_length if a.feasibility_stress_context else None,
          'stress_scope':'transient repeated real input IDs, appended labels ignored; never a train-pool artifact' if a.feasibility_stress_context else None,
          'started_unix':started,'deadline_unix':a.deadline,'versions':{'torch':torch.__version__,'transformers':transformers.__version__}}
    if init['added_parameters']>.03*init['base_parameters']:raise ValueError('Added parameter cap exceeded')
    root_value(lambda:atomic_json(out/'INITIALIZATION.json',init),dist)
    if a.loop=='on':root_value(lambda:atomic_json(out/'DECLARED_STRUCTURE.json',wrapped.declaration(
        'qwen3-14b-base' if config.model_type=='qwen3' else 'qwen3-30b-a3b-base')),dist)
    torch.cuda.reset_peak_memory_stats(device);trainer.train()
    budget_stop=False;step_limit=False;last_saved_step=cursor.optimizer_steps if a.resume else -1

    def consider_best(result):
        nonlocal best_checkpoint
        selection_mode='deep' if a.loop=='on' else 'off'
        if not nll_history or nll_history[-1]['optimizer_steps']!=cursor.optimizer_steps:return
        score=nll_history[-1]['scores'].get(selection_mode,{})
        if not score.get('complete') or score.get('nll') is None:return
        if best_checkpoint is None or score['nll']<best_checkpoint['dev_nll']:
            best_checkpoint={'checkpoint':{'path':result['path'],'manifest_sha256':result['manifest_sha256']},'dev_nll':score['nll'],
                'selection_mode':selection_mode,'optimizer_steps':cursor.optimizer_steps,
                'selection_rule':'lowest complete supplied dev-NLL; earliest checkpoint wins a tie'}
        root_value(lambda:atomic_json(out/'BEST_CHECKPOINT.json',best_checkpoint),dist)

    if a.resume:consider_best(checkpoints[-1])

    def save(reason):
        nonlocal last_saved_step
        clock.require_export_time()
        progress={'cursor':cursor.as_dict(),'clock':clock.state(),'reason':reason,
                  'feasibility_only':a.feasibility,'dev_nll':nll_history[-1] if nll_history else None,
                  'observed_modes':sorted(observed_modes),'best_checkpoint':best_checkpoint}
        path=out/f'checkpoint-{cursor.optimizer_steps:06d}'
        extra_state=wrapped.continue_head.state_dict() if a.loop=='on' else None
        extra_json={'loop_config.json':asdict(wrapped.loop_config)} if a.loop=='on' else None
        tic=time.monotonic()
        if a.checkpoint_mode=='full':
            result=save_checkpoint(path,trainer,optimizer,binding,progress,hf_model=native,
                tokenizer_dir=a.base_model,extra_state=extra_state,extra_json=extra_json,deadline_unix=a.deadline)
        else:
            result=save_weights_checkpoint(path,native,binding,progress,tokenizer_dir=a.base_model,
                extra_state=extra_state,extra_json=extra_json,deadline_unix=a.deadline)
        duration=time.monotonic()-tic
        max_duration=torch.tensor(duration,device=device);dist.all_reduce(max_duration,op=dist.ReduceOp.MAX)
        clock.observe_save(max_duration.item());checkpoints.append(result);last_saved_step=cursor.optimizer_steps
        root_value(lambda:atomic_json(out/'LATEST_CHECKPOINT.json',result),dist)
        consider_best(result)

    while cursor.epoch<a.epochs:
        epoch=cursor.epoch
        for plan in epoch_batches(view,epoch,a.seed,a.global_batch_size):
            if plan.batch_index<cursor.batch_index:continue
            if a.max_steps is not None and cursor.optimizer_steps>=a.max_steps:
                step_limit=True;break
            if not root_value(clock.may_start_update,dist):
                budget_stop=True;break
            mode=training_mode(a.loop=='on',cursor.optimizer_steps,a.shallow_every)
            lr=cosine_learning_rate(cursor.optimizer_steps,total_steps=total_steps,peak_lr=a.learning_rate,warmup_steps=warmup)
            if a.restart_warmup>0:lr*=min(1.0,(cursor.optimizer_steps-first_optimizer_step+1)/a.restart_warmup)
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            sums=torch.zeros(6,device=device,dtype=torch.float64)
            torch.cuda.reset_peak_memory_stats(device)
            tic=time.monotonic()
            if a.pack_tokens>0:
                from packing import packed_microbatches
                microbatches=packed_microbatches(view,plan,rank,world,a.pack_tokens,a.pack_rows)
            else:microbatches=rank_microbatches(plan,rank,world,a.microbatch_size)
            for mb in microbatches:
                batch=batch_for_rank(view,mb,pad_token_id=config.pad_token_id or 151643,device=device)
                if a.feasibility_stress_context:batch=stress_context_batch(batch,view.context_length)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    result=trainer(batch['input_ids'],batch['attention_mask'],batch['labels'],mode=mode)
                    objective=result['loss_sum']*averaged_gradient_loss_scale(plan.supervised_tokens,world)
                if not torch.isfinite(objective):raise FloatingPointError('Nonfinite training loss')
                objective.backward()
                sums+=torch.stack([result['loss_sum'].detach(),result['nll_sum'],
                    result['supervised_tokens'],result['halt_bce_sum'],result['halt_positive_tokens'],
                    batch['attention_mask'].sum()]).double()
            norm=torch.nn.utils.clip_grad_norm_(params,a.max_grad_norm,foreach=False,error_if_nonfinite=True)
            if isinstance(norm,DTensor):norm=norm.full_tensor()
            optimizer.step();torch.cuda.synchronize(device)
            observed_modes.add(mode)
            duration=time.monotonic()-tic
            duration_t=torch.tensor(duration,device=device);dist.all_reduce(duration_t,op=dist.ReduceOp.MAX)
            clock.observe_update(duration_t.item());dist.all_reduce(sums)
            if int(sums[2].item())!=plan.supervised_tokens:raise ValueError('Distributed loss denominator differs from schedule')
            cursor=cursor.advance(plan,batches_in_epoch=batch_count)
            peaks=torch.tensor([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)],device=device,dtype=torch.int64)
            dist.all_reduce(peaks,op=dist.ReduceOp.MAX)
            update={'cursor':cursor.as_dict(),'mode':mode,'learning_rate':lr,'gradient_norm':float(norm),
                'update_seconds':duration_t.item(),'response_tokens':plan.supervised_tokens,'input_tokens':plan.input_tokens,
                'executed_nonpadding_input_tokens':int(sums[5].item()),
                'microbatches_per_rank':len(microbatches),
                'executed_input_tokens_per_second':sums[5].item()/duration_t.item(),
                'response_tokens_per_second':plan.supervised_tokens/duration_t.item(),
                'stress_context':a.feasibility_stress_context,
                'objective_mean':(sums[0]/sums[2]).item(),'nll':(sums[1]/sums[2]).item(),
                'halt_bce_mean':(sums[3]/sums[2]).item(),'halt_positive_tokens':int(sums[4].item()),
                'peak_allocated_bytes':int(peaks[0]),'peak_reserved_bytes':int(peaks[1]),
                'optimizer_state_initialized':all(bool(optimizer.state[p]) for p in params),
                'remaining_seconds':clock.remaining(),'observed_unix':time.time()}
            report_best_effort(out/'PROGRESS.json',update,dist)
            report_best_effort(out/'updates'/f'{cursor.optimizer_steps:06d}.json',update,dist)
            epoch_end=cursor.batch_index==0
            if epoch_end and not a.skip_dev_nll and not a.feasibility:
                scores={m:evaluate(trainer,dev,mode=m,rank=rank,world=world,device=device,
                    pad=config.pad_token_id or 151643,deadline=a.deadline-clock.reserve_seconds)
                    for m in (('off','deep') if a.loop=='on' else ('off',))}
                nll_history.append({'optimizer_steps':cursor.optimizer_steps,'epoch':cursor.epoch,'scores':scores})
                report_best_effort(out/'DEV_NLL.json',nll_history,dist)
            if epoch_end or (a.save_every_steps and cursor.optimizer_steps%a.save_every_steps==0):save('epoch' if epoch_end else 'interval')
        if a.stop_epoch and cursor.epoch>=a.stop_epoch and cursor.batch_index==0:
            step_limit=True
        if budget_stop or step_limit:break
    if cursor.optimizer_steps!=last_saved_step:save('final')
    status=stop_status(cursor=cursor,target_epochs=a.epochs,budget_stop=budget_stop)
    if a.feasibility:
        modes_ok={'off','deep'}.issubset(observed_modes) if a.loop=='on' else 'off' in observed_modes
        status='feasibility_complete' if cursor.optimizer_steps>=a.max_steps and modes_ok else 'feasibility_incomplete'
    elif step_limit and cursor.epoch<a.epochs:status='step_limit_complete'
    summary={'schema':'looped-qwen/training-result/v1','status':status,'all_epochs_complete':cursor.epoch==a.epochs,
        'feasibility_only':a.feasibility,'binding':binding,'cursor':cursor.as_dict(),'clock':clock.state(),
        'observed_modes':sorted(observed_modes),
        'checkpoints':checkpoints,'best_checkpoint':best_checkpoint,'dev_nll':nll_history,'finished_unix':time.time(),
        'elapsed_seconds':time.time()-started,'resumable':a.checkpoint_mode=='full',
        'remote_volume_commit_verified':False,'resource_owner_must_commit_and_export':True,
        'no_test_set_access':True}
    clock.require_export_time()
    root_value(lambda:atomic_json(out/'SUMMARY.json',summary),dist)
    root_value(lambda:atomic_json(out/'FINAL_CHECKPOINT.json',checkpoints[-1]),dist)
    dist.barrier(group=CONTROL_GROUP)
    set_control_group(None);dist.destroy_process_group(CONTROL_GROUP);CONTROL_GROUP=None
    dist.destroy_process_group()


def main():
    args=parse_args()
    try:run(args)
    except BaseException as exc:
        if int(os.environ.get('RANK','0'))==0:
            try:atomic_json(Path(args.output)/'FAILURE.json',{'error':type(exc).__name__,'message':str(exc),
                'traceback':traceback.format_exc(),'observed_unix':time.time(),'loop':args.loop,
                'feasibility_only':args.feasibility})
            except Exception:pass
        raise


if __name__=='__main__':main()
