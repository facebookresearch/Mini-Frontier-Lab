from live import *
from audit import footer
from pack import wr
import tempfile
S='heredoc-quote-rewind'
def fix():
 s=S;p=R/'admitted'/s;w=R/'nrepairwork'/s;w.mkdir(exist_ok=True);shutil.copytree(p,w,dirs_exist_ok=True);sd=R/'sedfix'
 for dst in ('environment/work/model.py','tests/model.py'):shutil.copy(sd/'model.py',w/dst)
 f=w/'tests/fixtures.py';f.write_text(f.read_text().replace('def cases(','def old_cases(')+'\n'+(sd/'newcases.py').read_text()+'\ndef cases(seed):\n yield from old_cases(seed)\n yield from added(seed)\n')
 (w/'instruction.md').write_text((sd/'issue').read_text().rstrip()+'\n\n'+footer('sed',s)+'\n');ex="<<-  'aA0' \t\nprice:$n\n\taA0\n<<'Z'\n$open\n"
 import importlib.util
 sp=importlib.util.spec_from_file_location('mf',sd/'model.py');mo=importlib.util.module_from_spec(sp);sp.loader.exec_module(mo);expected=mo.rewrite(ex)
 assert expected=='<<-"aA0"\nprice:$n\n\taA0\n<<\'Z\'\n$open\n'
 (w/'environment/work/example.txt').write_text(ex);(w/'environment/work/example-result.txt').write_text(expected);wr(w/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/filter.sed <<'QUOTE_REWIND_END'\n"+(sd/'filter.sed').read_text()+'QUOTE_REWIND_END\n',0o755)
 ck="""import sys,time,resource
sys.path.insert(0,'/tests');import fixtures,model
from tapecheck import native
n=0
for seed in (714392,19523,921157):
 for s in fixtures.cases(seed):
  assert native('/work/filter.sed',s)==model.rewrite(s),repr(s)[:240];n+=1
print(n)
"""
 (sd/'check.py').write_text(ck)
 z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=500m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w/'tests')+':/tests:ro','-v',str(sd)+':/claim:ro','-v',str(w/'solution')+':/sol:ro','python:3.12-slim-bookworm','sh','-ec','mkdir -p /work; sh /sol/solve.sh; python3 /claim/check.py'],capture_output=True,timeout=100)
 if z.returncode:raise ValueError(z.stderr.decode()[-950:])
 n=int(z.stdout);new=digest(w);js(R/'nrepairmeta'/(s+'.json'),dict(s=s,method='sed',ok=True,dg=new,orig=digest(p),route='buffered-transcript-correction',cases=n))
 if not (R/'nrepairready'/s).is_dir():shutil.copytree(w,R/'nrepairready'/s)
 for d in ('admitted','finalpool','uppool','typedpool','derivepool','sealpool','editpool'):
  old=R/d/s
  if not old.is_dir():continue
  if "s_in_heredoc = '1'" not in (old/'environment/work/model.py').read_text():continue
  dd=R/'critique-rulings'/s;dd.mkdir(exist_ok=True);dg=digest(old);js(dd/(dg+'.json'),dict(status='DROP',source='desk-confirmed',method='sed',dg=dg,evidence='Original code tests q_in_heredoc but assigns a different state cell s_in_heredoc; delimiter test rejects all names containing 0, a or A. The earlier accepted input predicate did not repair its semantic model.'))
 print('SEDFIX',s,n,flush=True)
if __name__=='__main__':fix()
