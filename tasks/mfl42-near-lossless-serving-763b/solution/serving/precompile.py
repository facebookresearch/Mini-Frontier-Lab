"""Build Hopper attention scheduler and small Triton variants using installed sources."""
import json
import os
import sys
from pathlib import Path
import time
import torch

def attention_sets(model, maxlen, fp32, int32):
    from hopper_candidates import _choose
    block=int(model['candidate_block_size'])
    top=int(model['candidate_topk_blocks'])
    stride=max(top, 1+(maxlen+32*block-1)//(32*block))
    # For wider score arrays select() uses the installed vLLM kernel.
    limit=min(maxlen,262144)
    size=1<<top.bit_length()
    while size*block<=limit:
        for ends in (int32,int32[1:]):
            for bitmap in (int32,int32[1:]):
                _choose.warmup(fp32,None,ends,bitmap,size*block,size,stride,
                    top,block,False,1,size,num_warps=8,grid=(1,))
        size*=2

def main(seqs,maxlen):
    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _prepare_dflash_inputs_kernel as draft
    from vllm.models.deepseek_v41.common.ops.cache_utils import _compute_global_topk_indices_and_lens_kernel as index
    config=json.loads((Path(os.environ['MODEL_DIR'])/'config.json').read_text())
    model=config.get('text_config',config)
    token=int(model['dspark_noise_token_id'])
    dev=torch.device('cuda',0)
    sms=torch.cuda.get_device_properties(dev).multi_processor_count
    # MQA specialization uses the number of query rows rounded up to 32.
    # All intermediate lengths are possible with five variable-length drafts.
    cache=torch.full((6*seqs,1),128,device=dev,dtype=torch.int32)
    start=time.monotonic()
    for rows in range(32,6*seqs+1,32):
        for page in (32,64):
            get_paged_mqa_logits_metadata(cache[:rows],page,sms)
    torch.cuda.synchronize()
    print('Compiled attention scheduler for',6*seqs//32,'row buckets in',round(time.monotonic()-start,2),'seconds',flush=True)
    # warmup() compiles the kernel; it does not execute it on these dummy buffers.
    I,L,F,B=(torch.empty(32,device=dev,dtype=d) for d in (torch.int32,torch.int64,torch.float32,torch.bool))
    ptrs=[I,L,B,I,I,L,L,L,L,L,L,F,L,L,I,L,L,I,I,I,F,L,I]
    for tile in (8,16,32,64,128,256):
        draft.warmup(*ptrs,maxlen//64,token,64,6,5,seqs,16384,maxlen,0,
             SAMPLE_FROM_ANCHOR=True,PAD_SLOT_ID=-1,CP_SIZE=1,CP_INTERLEAVE=1,BLOCK_SIZE=tile,grid=(1,1))
    # Slice alignments of the request-row and validity arrays vary independently
    # when prefill and decode share a step. Each pointer is still naturally typed.
    for n in (32,64):
        for rid,valid in ((I,B),(I,B[1:]),(I[1:],B[1:])):
            index.warmup(I,512,I,I,512,512,rid,I,maxlen//64,n,valid,TRITON_BLOCK_SIZE=1024,grid=(1,))
    # Disjoint query slices can shift either int32 pointer by a few words.
    # A large radix selection can take several seconds to compile.
    attention_sets(model,maxlen,F,I)
    print('Compiled drafter and sparse index layouts; total',round(time.monotonic()-start,2),'seconds',flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
