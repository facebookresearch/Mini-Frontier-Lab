"""CPU integration: real compact ledger/RPC, synthetic native engine only."""
from array import array
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from qwen_dense_depth import bulk
from qwen_dense_depth.trace_state import DepthTraceState
from qwen_dense_depth.trace_rpc import QwenDenseDepthWorkerExtension


def lp(token):return -float(token)/10000


class Engine:
    def __init__(self,llm):
        self.llm=llm;self.requests={};self.retire=[];self.engine_core=self;self.shutdown_count=0
        self.max_active=0;self.params=[];self.finished_ids=[];self.steps=0
    def shutdown(self):self.shutdown_count+=1
    def has_unfinished_requests(self):return bool(self.requests)
    def add_request(self,key,prompt,params):
        self.requests[key]=(prompt['prompt_token_ids'],params);self.params.append(params)
        self.max_active=max(self.max_active,len(self.requests));return key
    def step(self):
        self.steps+=1;state=self.llm.state
        for key in self.retire:
            state.finish_request(key);state.release_request(key)
        self.retire=[]
        key=next(iter(self.requests));prompt,params=self.requests.pop(key)
        generated=[600+i%17 for i in range(params['max_tokens'])]
        if self.llm.stop_token:generated[-1]=151645
        try:state.request_status(key)
        except KeyError:state.register_request(key,prompt_tokens=len(prompt),cache_epoch=state.cache_epoch,mode=state.mode)
        count=len(prompt)+len(generated)-1
        positions=tuple(range(count));ticket=state.begin_chunk(key,positions=positions,mode=state.mode,cache_epoch=state.cache_epoch)
        ds=state.replay_depths_for_chunk(key,start_position=0,count=count) if state.mode=='replay' else [1+p%2 for p in positions]
        state.commit_chunk(ticket,selected_depths=ds,executed_depths=ds)
        probs=[{token:types.SimpleNamespace(logprob=lp(token))} for token in generated]
        if params.get('logprob_token_ids'):
            for token in params['logprob_token_ids']:probs[-1][token]=types.SimpleNamespace(logprob=lp(token))
        if self.llm.missing_logprob:probs[-1]={}
        out=types.SimpleNamespace(token_ids=generated,logprobs=probs,finish_reason='stop' if self.llm.stop_token else 'length',stop_reason=None)
        pprobs=[None]+[{token:types.SimpleNamespace(logprob=lp(token))} for token in prompt[1:]]
        result=types.SimpleNamespace(request_id=key,prompt_token_ids=prompt,outputs=[out],finished=True,prompt_logprobs=pprobs)
        self.retire.append(key);self.finished_ids.append(key)
        return [result]


class LLM:
    def __init__(self,*,mode='adaptive',concurrency=3,max_records=None):
        self.state=DepthTraceState(mode=mode,max_records=max_records or concurrency*20480,max_positions=20480)
        self.llm_engine=Engine(self);self.stop_token=False;self.missing_logprob=False
        self.model=types.SimpleNamespace(depth_trace_state=self.state)
        self.model.reset_depth_cache_state=lambda expected_epoch: {'expected_epoch':expected_epoch}
        self.model.install_depth_runtime=lambda runner:{}
        self.worker=QwenDenseDepthWorkerExtension();self.worker.rank=0
        self.worker.get_model=lambda:self.model;self.worker.model_runner=object()
        self.switches=0
    def collective_rpc(self,method,*,timeout,args,kwargs):
        return [getattr(self.worker,method)(*args,**kwargs)]
    def reset_prefix_cache(self,reset_running_requests=False):
        if self.llm_engine.has_unfinished_requests():return False
        self.llm_engine.retire=[];self.switches+=1;return True


def session(mode='adaptive',concurrency=3):
    llm=LLM(mode=mode,concurrency=concurrency)
    return bulk.BulkDepthSession(llm,mode=mode,capacity_receipt={'concurrency':concurrency,'max_model_len':20480,
        'native_capacity_checked':True,'preemption_supported':False},sampling_params_factory=lambda **kw:kw,
        max_num_batched_tokens=4096 if mode=='replay' else 1024)


def request(key='r',p=5,g=7):return {'key':key,'prompt_ids':list(range(100,100+p)),'max_tokens':g,'seed':6106}


class DecodeTests(unittest.TestCase):
    def test_real_rpc_alignment_final_input_and_stop_logprob(self):
        s=session();s.llm.stop_token=True
        rows=list(bulk.decode_with_traces(s,[request(p=5,g=7)]));r=rows[0]
        self.assertEqual(list(r['prompt_executed_depths']),[1,2,1,2])
        self.assertEqual(list(r['executed_depths']),[1,2,1,2,1,2,1])
        self.assertEqual(len(r['generated_ids']),len(r['sampled_logprobs']))
        self.assertEqual(r['sampled_logprobs'][-1],lp(151645))
        self.assertEqual(r['prompt_only_prediction_count'],4)
        self.assertEqual(r['prefill_input_count'],5)
        self.assertEqual(r['input_position_start'],4)
        self.assertEqual(s.state if hasattr(s,'state') else s.llm.state.status()['record_count'],0)
        self.assertEqual(s.last_run_stats['records_drained'],11)
        self.assertEqual(s.llm.switches,1)
    def test_single_prompt_single_generated_position(self):
        s=session();r=list(bulk.decode_with_traces(s,[request(p=1,g=1)]))[0]
        self.assertEqual(list(r['prompt_executed_depths']),[])
        self.assertEqual(list(r['executed_depths']),[1])
    def test_large_shard_collects_between_requests(self):
        s=session(concurrency=3)
        seen=0
        for row in bulk.decode_with_traces(s,(request(str(i),p=17,g=30) for i in range(1501))):
            self.assertEqual(len(row['generated_ids']),30);seen+=1
            self.assertLessEqual(s.llm.state.status()['request_count'],3)
        self.assertEqual(seen,1501)
        self.assertEqual(s.last_run_stats['records_drained'],1501*46)
        self.assertTrue(s.last_run_stats['verified_empty_after_collection'])
        self.assertLessEqual(s.llm.llm_engine.max_active,3)
        self.assertLessEqual(s.last_run_stats['peak_trace_storage_bytes'],3*46*2)
    def test_no_missing_sample_logprob_is_fabricated(self):
        s=session();s.llm.missing_logprob=True
        with self.assertRaisesRegex(ValueError,'Missing actual target'):list(bulk.decode_with_traces(s,[request()]))
        self.assertIsNotNone(s.llm.state.engine_error);self.assertTrue(s._closed)
        self.assertEqual(s.llm.llm_engine.shutdown_count,1)
    def test_duplicate_key_and_oversized_requests_fail_closed(self):
        for rows in [[request(),request()],[request(p=4097,g=16384)]]:
            s=session()
            with self.assertRaises(ValueError):list(bulk.decode_with_traces(s,rows))
            self.assertTrue(s._closed)
    def test_abandoned_iterator_poisons_and_shuts_down(self):
        s=session();it=bulk.decode_with_traces(s,[request('one'),request('two')]);next(it);it.close()
        self.assertTrue(s._closed);self.assertEqual(s.llm.llm_engine.shutdown_count,1)
    def test_exact_sampler_and_two_calls_same_session(self):
        s=session();list(bulk.decode_with_traces(s,[request()]));list(bulk.decode_with_traces(s,[request()]))
        self.assertEqual(len(set(s.llm.llm_engine.finished_ids)),2)
        p=s.llm.llm_engine.params[0]
        self.assertEqual(p['logprobs'],0);self.assertEqual(p['stop_token_ids'],[151645,151643])
        self.assertEqual({x:p[x] for x in bulk.CONTRACT_SAMPLER},bulk.CONTRACT_SAMPLER)
        with self.assertRaisesRegex(ValueError,'sampler'):list(bulk.decode_with_traces(s,[],sampler={}))
    def test_phase2_exact_budget_seed_and_separate_prefill(self):
        req=request(p=4096,g=16384);out={'key':'r','generated_ids':array('I',[800]*16384)}
        p2=bulk.phase2_request(req,out,[198,151668,271])
        self.assertEqual(p2['max_tokens'],1021);self.assertEqual(p2['seed'],14025)
        self.assertEqual(len(p2['prompt_ids'])+p2['max_tokens'],20480)
        self.assertEqual(p2['key'],'r:phase2');self.assertEqual(p2['forcing_header_tokens'],3)
        s=session();r=list(bulk.decode_with_traces(s,[p2]))[0]
        self.assertEqual(r['phase'],'phase2');self.assertEqual(r['original_prompt_tokens'],4096)
        self.assertEqual(len(r['prompt_executed_depths']),4096+15360+3-1)
        self.assertEqual(len(r['executed_depths']),1021)
    def test_phase2_header_is_bound_when_tokenizer_is_supplied(self):
        req=request(p=5,g=16384);out={'key':'r','generated_ids':[800]*16384}
        tokenizer=types.SimpleNamespace(encode=lambda text,add_special_tokens:[198,151668,271])
        row=bulk.phase2_request(req,out,[198,151668,271],tokenizer=tokenizer)
        self.assertTrue(row['forcing_header_tokenizer_verified'])
        with self.assertRaisesRegex(ValueError,'artifact tokenizer'):
            bulk.phase2_request(req,out,[198,151668,999],tokenizer=tokenizer)
        with self.assertRaisesRegex(ValueError,'thinking-close'):
            bulk.phase2_request(req,out,[198,271])
    def test_prompt_count_metadata_cannot_invent_or_lose_positions(self):
        for extra in [{'original_prompt_tokens':-1}, {'forced_prefix_tokens':1},
                      {'phase':'phase2','original_prompt_tokens':1,'forced_prefix_tokens':1,'forcing_header_tokens':1},
                      {'phase':'phase2','original_prompt_tokens':3,'forced_prefix_tokens':-1,'forcing_header_tokens':3}]:
            s=session()
            with self.assertRaisesRegex(ValueError,'count'):list(bulk.decode_with_traces(s,[{**request(),**extra}]))
    def test_empty_decode_and_session_close_are_explicit(self):
        s=session();self.assertEqual(list(bulk.decode_with_traces(s,[])),[])
        self.assertEqual(s.last_run_stats['requests_completed'],0)
        s.close();s.close();self.assertEqual(s.llm.llm_engine.shutdown_count,1)
    def test_different_compact_inline_request_identity_rejected(self):
        with self.assertRaisesRegex(ValueError,'identity'):
            bulk._request_trace({'requests':{'a':{'request_id':'b'}}},'a')


class ReplayTests(unittest.TestCase):
    def test_prompt_targets_and_named_last_target_exact_full_plan(self):
        s=session('replay',1)
        row={'key':'audit','prompt_ids':[10,11,12],'generated_ids':[21,22,23],
             'prompt_depths':array('B',[2,1]),'generated_depths':array('B',[1,2,1])}
        r=list(bulk.replay_with_plan(s,[row]))[0]
        self.assertEqual(list(r['target_logprobs']),[lp(21),lp(22),lp(23)])
        self.assertEqual(list(r['executed_depths']),[1,2,1]);self.assertEqual(list(r['prompt_executed_depths']),[2,1])
        self.assertEqual(r['auxiliary_executed_inputs'],0)
        self.assertEqual(r['logprob_sources'],{'prompt_logprob_targets':2,'named_next_token_targets':1})
        params=s.llm.llm_engine.params[0]
        self.assertIsNone(params['logprobs']);self.assertEqual(params['logprob_token_ids'],[23])
        self.assertEqual(params['prompt_logprobs'],0)
        self.assertNotIn('allowed_token_ids',params)
    def test_single_generated_target_and_maximum_context_need_no_auxiliary_depth(self):
        for p,g in [(1,1),(4096,16384)]:
            s=session('replay',1)
            row={'key':'audit','prompt_ids':[10]*p,'generated_ids':[21]*g,
                 'prompt_depths':[1]*(p-1),'generated_depths':[2]*g}
            r=list(bulk.replay_with_plan(s,[row]))[0]
            self.assertEqual(len(r['target_logprobs']),g)
            self.assertEqual(list(r['executed_depths']),[2]*g)
            self.assertEqual(s.last_run_stats['records_drained'],p+g-1)
    def test_counts_alone_or_wrong_prefix_plan_rejected(self):
        row={'key':'audit','prompt_ids':[10,11],'generated_ids':[21],'prompt_depths':[],'generated_depths':[2]}
        with self.assertRaisesRegex(ValueError,'every prompt'):list(bulk.replay_with_plan(session('replay',1),[row]))
    def test_replay_requires_dedicated_exclusive4096_session(self):
        for s in [session('adaptive',1),session('replay',2)]:
            with self.assertRaises(ValueError):list(bulk.replay_with_plan(s,[]))


class CapacityConstructionTests(unittest.TestCase):
    def reports(self,candidate,bound,verify,ceiling):
        return [{'schema':'looped-qwen/native-capacity/v1','num_blocks':1+1280*bound,'block_size':16,
            'max_model_len':20480,'configured_max_num_seqs':candidate,'cache_groups':1,'null_blocks_reserved':1,
            'ordinary_attention_layers':40,'repeated_attention_layers':12,'layer_coverage_verified':True,
            'block_sizes_verified':True,'native_preemption_supported':False,'native_capacity_verified':verify,
            'sequence_ceiling':ceiling}]
    def factory(self,bounds):
        engines=[]
        def make(**kw):
            x=LLM(concurrency=kw['max_num_seqs']);x.candidate=kw['max_num_seqs'];x.kw=kw
            x.bound=bounds[len(engines)];engines.append(x);return x
        def rpc(llm,op,**kw):
            if op=='install':return [{**llm.state.status(),'worker_rank':0}]
            if op=='capacity':return self.reports(llm.candidate,llm.bound,kw['verify'],kw['sequence_ceiling'])
            raise AssertionError(op)
        return engines,make,rpc
    def test_profile_reload_matches_actual_final_capacity_and_guard(self):
        engines,factory,rpc=self.factory([9,9])
        with tempfile.TemporaryDirectory() as tmp,patch.object(bulk,'call_depth_rpc',rpc):
            Path(tmp,'config.json').write_text('{}')
            s=bulk.create_session(tmp,engine_factory=factory,sampling_params_factory=lambda **kw:kw)
            self.assertEqual([x.candidate for x in engines],[64,9]);self.assertEqual(s.concurrency,9)
            self.assertEqual(engines[0].llm_engine.shutdown_count,1)
            self.assertEqual(s.capacity_receipt['physical_capacity_maximum'],9)
            self.assertTrue(s.capacity_receipt['native_capacity_checked'])
            s.close();self.assertEqual(engines[-1].llm_engine.shutdown_count,1)
    def test_capacity_cycle_stops_without_serving(self):
        engines,factory,rpc=self.factory([9,8,9])
        with tempfile.TemporaryDirectory() as tmp,patch.object(bulk,'call_depth_rpc',rpc):
            Path(tmp,'config.json').write_text('{}')
            with self.assertRaises(RuntimeError):bulk.create_session(tmp,engine_factory=factory,sampling_params_factory=lambda **kw:kw)
        self.assertTrue(all(x.llm_engine.shutdown_count==1 for x in engines))
        self.assertTrue(all(not x.llm_engine.params for x in engines))


if __name__=='__main__':unittest.main()
