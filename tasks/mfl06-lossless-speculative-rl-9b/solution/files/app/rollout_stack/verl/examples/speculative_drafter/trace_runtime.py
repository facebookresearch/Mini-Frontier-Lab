"""Make a disposable vLLM import tree, with the rollout overlays and one training-data hook."""
import argparse,importlib.util,shutil
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--bank',action='store_true');a=p.parse_args()
    src=Path(__file__).resolve().parent
    stock=Path(importlib.util.find_spec('vllm').origin).parent
    rt=a.out/'vllm';rt.mkdir(parents=True,exist_ok=True)
    for f in stock.rglob('*'):
        rel=f.relative_to(stock);q=rt/rel
        if '__pycache__' in rel.parts or f.suffix=='.pyc':continue
        if f.is_dir():q.mkdir(parents=True,exist_ok=True)
        elif f.is_file() and not q.exists():q.symlink_to(f)
    for f in (src.parents[2]/'engine_overlays').rglob('*.py'):
        q=rt/f.relative_to(src.parents[2]/'engine_overlays');q.parent.mkdir(exist_ok=True,parents=True)
        if q.is_symlink():q.unlink()
        shutil.copy2(f,q)
    # If the deployment uses a different inference optimization, reproduce
    # the original data-generating proposal interface during this build.
    for f in (src/'training_engine').rglob('*.py'):
        q=rt/f.relative_to(src/'training_engine')
        q.parent.mkdir(parents=True,exist_ok=True)
        if q.is_symlink():q.unlink()
        shutil.copy2(f,q)
    e=rt/'v1/spec_decode/eagle.py';s=e.read_text()
    key='            self.compact_proposals.begin(sampling_metadata, self.runner.input_batch.req_ids)'
    assert s.count(key)==1
    s=s.replace(key,'''            if not hasattr(self,"_hint_recorder"):
                from vllm.v1.spec_decode.hint_record import HintRecorder
                self._hint_recorder=HintRecorder()
            self._hint_recorder.collect(self,target_token_ids,target_positions,token_indices_to_sample,
                                        self.hidden_states[:num_tokens],next_token_ids,common_attn_metadata)
'''+key)
    e.write_text(s)
    if a.bank:
        # The data-generating drafter does not yet contain a branch bank.
        # Give the build-only recorder access to exactly the same previous
        # policy rows that the trained bank will read online.
        runner=rt/'v1/worker/gpu_model_runner.py'
        r=runner.read_text()
        flag='use_branch_scores = (self.history_mtp and\n                        getattr(self.speculative_config.draft_model_config.hf_text_config,\n                                "mtp_counterfactual_bank", False))'
        if r.count(flag)!=1:raise RuntimeError("cannot locate the compact verifier's branch-score scope")
        runner.write_text(r.replace(flag, "use_branch_scores = self.history_mtp"))
        s=e.read_text().replace('from vllm.v1.spec_decode.hint_record import HintRecorder','from vllm.v1.spec_decode.bank_record import BankRecorder as HintRecorder')
        s=s.replace('self.hidden_states[:num_tokens],next_token_ids,common_attn_metadata)','self.hidden_states[:num_tokens],next_token_ids,common_attn_metadata,history_features)')
        e.write_text(s)
        out=rt/'v1/spec_decode/bank_record.py'
        if out.is_symlink():out.unlink()
        shutil.copy2(src/'bank_record.py',out)
    dest=rt/'v1/spec_decode/hint_record.py'
    if dest.is_symlink():dest.unlink()
    shutil.copy2(src/'hint_record.py',dest)
if __name__=='__main__':main()
