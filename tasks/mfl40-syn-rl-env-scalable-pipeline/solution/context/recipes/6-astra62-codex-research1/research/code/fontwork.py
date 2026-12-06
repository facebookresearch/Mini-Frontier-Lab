"""A real compiler+shaper deployment task with separate pure semantic evaluation and differentiated defects."""
from live import *
from pack import wr,TEST,TOML
import tempfile
FONTIO="""Install self-contained Adobe feature source at `/work/features.fea`. The plotter compiles it into a fresh font with fonttools==4.68.0 and shapes runs with HarfBuzz 6.0.0. It loads no submitted Python, prebuilt font, or other resource. The public `/work/host.py` constructs the face and invokes the shaper; `/work/model.py` supplies the glyph inventory and horizontal widths (1000 units per em), accepted feature tags, input predicate valid_job, and exact result expected(job). Apply the requested features on a left-to-right Latin-script run. The flag list selects enabled tags; all other listed tags are explicitly disabled. The face has no default layout data before your source is compiled.

For each final glyph the host records [glyph name, x advance, y advance, x offset, y offset] in font units, in shaped order. With no positioning adjustment, the glyph takes its declared horizontal advance and the other three integers are zero. The JSON files `/work/example.json` and `/work/example-result.json` are a worked pair. Run `python3 /work/host.py /work/features.fea /work/example.json` to inspect a job. The implementation is the feature source itself and must handle any admitted run without reading its JSON separately."""
RUN="""import os,sys,copy,json
from pathlib import Path
import host,model,fixtures
mode=os.environ.get('FONT_MODE','test');sol='/work/features.fea' if mode=='test' else '/src/features.fea';face=host.make(sol);mut=[host.make(str(p)) for p in sorted(Path('/src').glob('mutant*.fea'))] if mode!='test' else []
killed=[0]*len(mut);seed0=714392;n=0;var=set();ex=None
for seed in ([seed0,19231,700511] if mode!='test' else [seed0]):
 for job in fixtures.cases(seed):
  assert model.valid_job(job);expected=model.expected(copy.deepcopy(job));got=host.render(face,job)
  if got!=expected:raise ValueError(str([job,expected[:20],got[:20]])[:2400])
  var.add(json.dumps(expected));n+=1
  if ex is None and job['glyphs'] and len(job['enabled'])==len(model.TAGS):ex=[job,expected]
  for j,f in enumerate(mut):
   if killed[j]<4 and host.render(f,job)!=expected:killed[j]+=1
if mode!='test':
 assert len(var)>10 and len(killed)>=3 and min(killed)>=1,(len(var),killed)
 print(json.dumps(dict(example=ex,comparisons=n,distinct=len(var),mutants=killed)))
"""
def build(s,k):
    src=R/'fontsrc'/k;st=R/'fontstage'/s;st.mkdir(parents=True,exist_ok=True)
    for f in src.glob('*'):
        if f.is_file():shutil.copy(f,st/f.name)
    shutil.copy(R/'fonthost.py',st/'host.py');(st/'run.py').write_text(RUN)
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=800m','--pids-limit=34','--tmpfs','/tmp:rw,size=25m','-e','FONT_MODE=capture','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(st)+':/src:ro','forge-local-font','python3','/src/run.py'],capture_output=True,timeout=100)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-2600:])
    meta=json.loads(z.stdout);ex=meta.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as xyz:
        t=Path(xyz)/'task';pu=t/'environment/work';te=t/'tests';pu.mkdir(parents=True);te.mkdir()
        for dst in (te,pu):
            for n in ('host.py','model.py'):shutil.copy(st/n,dst/n)
        for n,v in zip(('example.json','example-result.json'),ex):wr(pu/n,json.dumps(v,indent=2)+'\n')
        wr(t/'instruction.md',(src/'issue').read_text().strip()+'\n\n'+FONTIO+'\n');wr(t/'task.toml',TOML);wr(t/'environment/Dockerfile',(R/'images/font/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/features.fea <<'FONT_POLICY_END'\n"+(src/'features.fea').read_text().rstrip()+'\nFONT_POLICY_END\n',0o755);shutil.copy(st/'fixtures.py',te/'fixtures.py');wr(te/'verify.py',RUN.replace("mode=os.environ.get('FONT_MODE','test')","mode='test'"));wr(te/'test.sh',TEST,0o755);meta.update(method='fontshape',size=sum(p.stat().st_size for p in t.rglob('*') if p.is_file()));t.rename(R/'candidates'/s)
    js(R/'meta'/(s+'.json'),meta);print('FONT',s,meta,flush=True)
if __name__=='__main__':
    s,k=sys.argv[1:3];(R/'ideas'/s).write_text('fontshape|'+(R/'fontsrc'/k/'issue').read_text().splitlines()[0][:320]);build(s,k)
