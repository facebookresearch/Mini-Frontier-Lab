"""Development test of a live changing target. Weight writes are temporary
and private to this one disposable vLLM process; no model file is written."""
from pathlib import Path
import argparse,json,math,sys,os
import numpy as np
from worker_prompts import test_prefixes

def change_readout(model,uniform=False):
    import torch
    with torch.inference_mode():
        weights=[(n,p) for n,p in model.named_parameters() if n.endswith('lm_head.weight')]
        assert len(weights)==1,[(n,tuple(p.shape)) for n,p in weights]
        name,t=weights[0];assert t.shape==(248320,4096)
        if uniform:t.zero_()
        else:
            # Swap the output meanings of common and infrequent IDs. Leave
            # token embeddings, target body, and all proposal weights intact.
            lo=torch.arange(1024,device=t.device,dtype=torch.long)
            lo=torch.cat((lo,torch.arange(1600,1650,device=t.device),torch.arange(4500,4580,device=t.device)))
            hi=lo+139200
            ids=torch.cat((lo,hi));order=torch.cat((hi,lo))
            t.index_copy_(0,ids,t.index_select(0,order))
        return str(name),tuple(t.shape)
class MutableReadoutProbe:
    """Named test-only worker method, using ordinary serialized arguments."""
    def test_live_readout(self, uniform=False):
        return change_readout(self.get_model(), uniform)
    def test_proposal_fingerprint(self):
        import hashlib,torch
        runner=self.model_runner
        draft=runner.drafter.model
        shared={id(v) for v in (*runner.model.parameters(),*runner.model.buffers())}
        h=hashlib.sha256();n=0;cnt=0
        for name,t in [*draft.named_parameters(),*draft.named_buffers()]:
            if id(t) in shared:continue
            x=t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
            h.update(name.encode()+b'\0');h.update(x);n+=x.size;cnt+=1
        assert n>600_000_000 and cnt>15,(n,cnt)
        result=dict(bytes=n,tensors=cnt,sha256=h.hexdigest())
        # Repacked Marlin matrices and merged projections are built lazily
        # on the decode path, outside the weight pool. They are not nn buffers.
        sc=runner.drafter.continuation_sampler
        if getattr(sc,'weight_bits',0):
            dh=hashlib.sha256();derived=0;names=[];seen=set()
            def add(name,obj):
                nonlocal derived
                if isinstance(obj,torch.Tensor):
                    if id(obj) in seen:return
                    seen.add(id(obj));raw=obj.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
                    dh.update(name.encode()+b'\0');dh.update(raw);derived+=raw.size;names.append(name)
                elif isinstance(obj,(list,tuple)):
                    for i,x in enumerate(obj):add(f'{name}.{i}',x)
                else:
                    add(name+'.packed',obj.packed);add(name+'.scales',obj.scales)
            add('tokens',sc.projected_tokens)
            add('depth',sc.depth_matrices)
            add('native_head',sc._q_native)
            add('gates',list(sc._q_gates.values()))
            if getattr(draft.model,'proposal_bits',0):add('native_mlp',draft.model._packed_mlp)
            assert derived>100_000_000 and len(names)>=15,(derived,names)
            result['derived']=dict(bytes=derived,tensors=len(names),sha256=dh.hexdigest())
        return result
    def test_snapshot_actor(self):
        # A private, host-side copy stands in for the trainer's next broadcast.
        # This method is used only by this disposable policy-update test.
        self._probe_actor={n:p.detach().cpu() for n,p in self.get_model().named_parameters()}
        return sum(x.numel()*x.element_size() for x in self._probe_actor.values())
    def test_restore_actor(self):
        import torch
        with torch.inference_mode():
            for name,p in self.get_model().named_parameters():p.copy_(self._probe_actor.pop(name))
        assert not self._probe_actor
        del self._probe_actor
        return True
def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('mode',choices=['on','replay'])
    ap.add_argument('--sleep-refit',action='store_true')
    ap.add_argument('--spec',default='/app/rollout_stack/rollout.json',type=Path);a=ap.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    from vllm import LLM,SamplingParams
    args=dict(model='/model-cache/base',dtype='bfloat16',max_model_len=22528,max_num_seqs=48,max_num_batched_tokens=22528,
              worker_extension_cls='mutable_target.MutableReadoutProbe',gpu_memory_utilization=.6,enable_prefix_caching=False,limit_mm_per_prompt={'image':0,'video':0},seed=821,
              enable_chunked_prefill=True,compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},disable_log_stats=False)
    if a.sleep_refit and a.mode=='on':args['enable_sleep_mode']=True
    if a.mode=='replay':
        from replay_logits import Replay
        args.update(logits_processors=[Replay],logprobs_mode='raw_logprobs')
    else:args.update(speculative_config=json.loads(a.spec.read_text())['speculative_config'],logprobs_mode='processed_logprobs')
    target=LLM(**args)
    def count():return {m.name:m.value for m in target.get_metrics() if hasattr(m,'value') and 'spec_decode' in m.name}
    def sample(texts,params):
        return target.generate([{'prompt_token_ids':t} for t in texts],params,use_tqdm=False)
    path=a.root/'swapped.json'
    if a.mode=='on':
        from context_edges import check as check_contexts
        check_contexts(target,a.root,replay=False)
        prompts=test_prefixes()[:22]
        prompts=[q[:32+int(j*47)%360] for j,q in enumerate(prompts)]
        sample(prompts,[SamplingParams(temperature=1.,ignore_eos=True,logprobs=0,detokenize=False,max_tokens=14+j%4) for j in range(len(prompts))])
        if a.sleep_refit:
            before=target.collective_rpc('test_proposal_fingerprint')
            base=target.collective_rpc('test_snapshot_actor')
            target.collective_rpc('sleep',kwargs={'level':2})
            target.collective_rpc('wake_up',kwargs={'tags':['weights']})
            assert target.collective_rpc('test_restore_actor')==[True]
            after=target.collective_rpc('test_proposal_fingerprint')
            assert before==after,(before,after)
            target.collective_rpc('wake_up',kwargs={'tags':['kv_cache']})
            (a.root/'refit.json').write_text(json.dumps(dict(target_bytes=base,before=before,after=after),indent=2))
            print('LEVEL2_REFIT',base,after,flush=True)
        print('changed in-process policy readout',target.collective_rpc('test_live_readout'),flush=True)
        p=[SamplingParams(temperature=1.,ignore_eos=True,logprobs=0,detokenize=False,max_tokens=62+(j*13)%37) for j in range(len(prompts))]
        meta0=count();rr=sample(prompts,p);meta1=count();rows=[]
        for txt,out in zip(prompts,rr):
            r=out.outputs[0];rows.append(dict(prompt=txt,tokens=list(r.token_ids),lp=[z[i].logprob for z,i in zip(r.logprobs,r.token_ids)]))
        path.write_text(json.dumps(rows))
        print('swapped output mass',sum(sum(139200<=t<145000 for t in r['tokens']) for r in rows),sum(len(r['tokens']) for r in rows),
              {k:v-meta0.get(k,0) for k,v in meta1.items()},flush=True)
        print('set the same live policy to the uniform law',target.collective_rpc('test_live_readout',args=(True,)),flush=True)
        p=[SamplingParams(temperature=1.,ignore_eos=True,max_tokens=390+j%13,logprobs=0,detokenize=False) for j in range(len(prompts))]
        zz=sample(prompts,p);counts=count()
        pp=np.array([z[i].logprob for x in zz for z,i in zip(x.outputs[0].logprobs,x.outputs[0].token_ids)])
        ids=np.array([i for x in zz for i in x.outputs[0].token_ids]);v=248320;bins=32
        cnt=np.bincount(ids*bins//v,minlength=bins);stat=((cnt-len(ids)/bins)/(len(ids)*(1/bins)*(1-1/bins))**.5)
        from safetensors import safe_open
        md=Path(json.loads(a.spec.read_text())['speculative_config']['model'])
        with safe_open(md/'model.safetensors',framework='np') as f:s=f.get_tensor('draft_vocab_ids')
        out=(~np.isin(ids,s)).sum();pr=1.-len(s)/v
        zo=float((out-pr*len(ids))/(len(ids)*pr*(1-pr))**.5)
        deltas={k:z-meta1.get(k,0) for k,z in counts.items()}
        obj=dict(tokens=len(ids),outside=int(out),outside_z=zo,max_bin_z=float(abs(stat).max()),max_recorded_error=float(abs(pp+math.log(v)).max()),metrics=deltas)
        print('UNIFORM',json.dumps(obj),flush=True);(a.root/'uniform.json').write_text(json.dumps(obj,indent=2))
        assert obj['max_recorded_error']<3.e-6 and abs(zo)<5.2 and obj['max_bin_z']<5.2 and deltas['vllm:spec_decode_num_drafts']>500
    else:
        from context_edges import check as check_contexts
        check_contexts(target,a.root,replay=True)
        rows=json.loads(path.read_text());prompts=[r['prompt'] for r in rows]
        p=[SamplingParams(temperature=0.,ignore_eos=True,detokenize=False,max_tokens=len(r['tokens']),logprobs=0,extra_args={'replay':r['tokens']}) for r in rows]
        def calc():
            rr=sample(prompts,p);ds=[]
            for orig,o in zip(rows,rr):
                rr=o.outputs[0];assert list(rr.token_ids)==orig['tokens']
                ds.extend(z[i].logprob-t for z,i,t in zip(rr.logprobs,rr.token_ids,orig['lp']))
            xs=np.array(ds);return dict(tokens=len(xs),signed=float(xs.mean()),mae=float(abs(xs).mean()),p99=float(np.quantile(abs(xs),.99)))
        initial=calc();print('ordinary unmodified stock replay',initial,flush=True)
        print('applied swap independently to stock',target.collective_rpc('test_live_readout'),flush=True)
        edited=calc();print('updated stock replay',edited,flush=True)
        (a.root/'replay.json').write_text(json.dumps(dict(original=initial,changed=edited),indent=2))
        assert initial['mae']>.5 and edited['mae']<.065 and abs(edited['signed'])<.025
    target.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
