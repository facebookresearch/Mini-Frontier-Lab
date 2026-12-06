"""Test-only conditional Markov distribution exposed through a public vLLM processor."""
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
import torch
class KnownLaw(AdapterLogitsProcessor):
    def is_argmax_invariant(self):return False
    def new_req_logits_processor(self,params):
        if not params.extra_args or 'law_tokens' not in params.extra_args:return None
        ids=list(params.extra_args['law_tokens'])
        # Each last token and each step imply a different categorical law.
        def replace_history(prompt_ids,history,logits):
            last=ids.index(history[-1]) if history and history[-1] in ids else len(prompt_ids)%4
            shift=(last+len(history))%4
            logits.fill_(-float('inf'))
            for i,t in enumerate(ids):logits[t]=(0.,.9,-1.6,.3)[(i+shift)%4]
            return logits
        return replace_history
