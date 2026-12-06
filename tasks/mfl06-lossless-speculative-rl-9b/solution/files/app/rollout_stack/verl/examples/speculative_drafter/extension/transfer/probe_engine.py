"""Build a disposable, instrumented vLLM tree. The hooks observe only the proposal."""
from pathlib import Path
import argparse,importlib.util,os,re,shutil
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('overlays',type=Path);a=p.parse_args()
 root=a.out/'vllm';stock=Path(importlib.util.find_spec('vllm').origin).parent
 for directory,ds,fs in os.walk(stock):
  ds[:]=[v for v in ds if v!='__pycache__'];q=root/Path(directory).relative_to(stock);q.mkdir(exist_ok=True,parents=True)
  for f in fs:
   if not f.endswith('.pyc') and not (q/f).exists():(q/f).symlink_to(Path(directory)/f)
 for f in a.overlays.rglob('*.py'):
  q=root/f.relative_to(a.overlays);q.parent.mkdir(parents=True,exist_ok=True)
  if q.is_symlink():q.unlink()
  shutil.copyfile(f,q)
 def subst(text,a,b):
  if text.count(a)!=1:raise ValueError('Unexpected build-time interface: '+a)
  return text.replace(a,b)
 p=root/'v1/worker/gpu_model_runner.py';s=p.read_text()
 s,n=re.subn(r'(?ms)^                use_branch_scores = .*?\n(?=                if use_branch_scores:)', '                use_branch_scores = self.history_mtp\n',s)
 if n!=1:raise ValueError('Unexpected compact branch handoff')
 p.write_text(s)
 p=root/'v1/spec_decode/compact_mtp.py';s=p.read_text()
 if 'self.echo_source=source' not in s:s=subst(s,'        index=(self.vocab_ids','        self.echo_source=source\n        index=(self.vocab_ids')
 p.write_text(s)
 p=root/'v1/spec_decode/history_search.py';s=p.read_text()
 s=subst(s,'        self.locations={};self.req=', '''        from .training_feedback import EchoRecorder
        self.recorder=EchoRecorder(self)
        self.locations={};self.req=''')
 s=subst(s,'            self.text.index_fill_(0,ix,-1);','            self.recorder.reset(ix)\n            self.text.index_fill_(0,ix,-1);')
 s=subst(s,'            if stochastic:\n','            if stochastic:\n                from .training_feedback import save_rep\n                save_rep(self.proposals,state,d)\n')
 s=subst(s,'        if pos.ndim==2:pos=pos[0]\n','        if pos.ndim==2:pos=pos[0]\n        self.recorder.observe(engine,slots,token_ids,pos,ix,meta)\n')
 p.write_text(s);shutil.copyfile(Path(__file__).with_name('record.py'),p.with_name('training_feedback.py'))
if __name__=='__main__':main()
