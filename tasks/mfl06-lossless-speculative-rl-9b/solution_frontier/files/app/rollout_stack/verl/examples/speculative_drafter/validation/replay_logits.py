from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
class Replay(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False
    def new_req_logits_processor(self,params):
        if not params.extra_args or 'replay' not in params.extra_args:
            return None
        ids=params.extra_args['replay']
        def force(output_ids,logits):
            t=ids[min(len(output_ids),len(ids)-1)]
            logits.fill_(-float('inf'))
            logits[t]=0
            return logits
        return force
