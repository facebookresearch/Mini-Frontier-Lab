"""Exercise final assembly in an empty directory, starting at the outputs of completed fits."""
import contextlib, hashlib, io, json, shutil, tempfile, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
import rounds, intact, guardscale, pairedparents, trajectory, commonrole, predecessors, extended, fusion, softcue
from ops import C, SHORT, S as SRC, X as WORK, ROOT
RES=Path('/var/log/rsi/results')
raw={'base','r3','r4','r5','native6','pref2'}
post={'back91','back95','legacy67','klplus','klminus','apart4','toward4','apartbase','towardbase','pathmean','graft','tail','up','mix','softcue','fusion'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def live(c,n):return json.loads((WORK/'specs'/f'{SHORT[c]}_{n}.json').read_text())
def vals(s):
    d=torch.load(s['file'],map_location='cpu',weights_only=False)
    return {int(l):v.detach().float().cpu()*float(s['scale']) for l,v in d['vecs'].items()}
def hvec(v):
    h=hashlib.sha256()
    for l,t in sorted(v.items()):h.update(bytes([l]));h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()
def run(choices=None):
    # Do not copy already calculated compositions into the temporary runs directory.
    # A fitted leaf is admitted at its checkpoint boundary; this check does not retrain it.
    entries=([live(c,n) for c,n in choices.items()] if choices is not None else
        [s for p in sorted((WORK/'specs').glob('*.json')) if (s:=json.loads(p.read_text()))['name'] in raw|post])
    refs={(s['c'],s['name']):s for s in entries}
    with tempfile.TemporaryDirectory(prefix='muse-assembly-') as td:
        t=Path(td);ss=t/'runs';x=t/'work';ss.mkdir();(x/'specs').mkdir(parents=True)
        for c in C:
            for stage in ['r3','r4','r5','r6','r7u']:
                f=SRC/f'{c}_{stage}.last.pt'
                if f.is_file():shutil.copyfile(f,ss/f.name)
        for f in SRC.glob('z_*.last.pt'):
            if f.name.startswith(('z_sci_','z_but_')):shutil.copyfile(f,ss/f.name)
        if (WORK/'trajectory').is_dir():shutil.copytree(WORK/'trajectory',x/'trajectory')
        def ready(pred,*_args,**_kwargs):
            assert pred(),'missing prerequisite at the declared fit boundary'
        with contextlib.ExitStack() as patch:
            from unittest.mock import patch as change
            mods=[rounds,intact,guardscale,pairedparents,trajectory,commonrole,predecessors,extended,fusion,softcue]
            for m in mods:
                patch.enter_context(change.object(m,'S',ss));patch.enter_context(change.object(m,'X',x))
                patch.enter_context(change.object(m,'waitfor',ready))
            built={}
            def build(c,n):
                if (c,n) in built:return built[c,n]
                if n=='base' or n=='r3':
                    p,j,g=rounds.target(c,n);ready(lambda:rounds.done(j));rounds.save_spec(c,n,p,g)
                elif n in {'r4','r5','native6'}:intact.form(c,n)
                elif n=='pref2':predecessors.form(c,n)
                elif n in {'back91','back95'}:build(c,'base');guardscale.form(c,n)
                elif n in {'legacy67','klplus','klminus'}:pairedparents.form(c,n)
                elif n in {'apart4','toward4','apartbase','towardbase'}:commonrole.form(c,n)
                elif n in {'pathmean','graft'}:trajectory.form(c,n)
                elif n in {'tail','up'}:
                    build(c,'base');extended.mkspec(c,n,[('base',1.)],gains=(.965,1.01,1.13) if n=='tail' else (1.045,)*3)
                elif n=='softcue':build(c,'cue0');softcue.create(c)
                elif n=='mix':
                    for p in ['arith','proj1']:build(c,p)
                    extended.mkspec(c,n,[('arith',.48),('proj1',.52)],gains=(.99,1.,1.055))
                elif n=='fusion':
                    cfg=json.loads((ROOT/'fusion_fixed.json').read_text())[c] if choices else json.loads((WORK/f'fusion_{c}.json').read_text())
                    for p,w in cfg['terms']:build(c,p)
                    fusion.form(c,cfg)
                else:
                    # The declared fit's output is the input for this CPU-only replay.
                    real=live(c,n);src=Path(real['file']);p=ss/src.name;shutil.copyfile(src,p)
                    rounds.save_spec(c,n,p,real['scale'])
                sp=rounds.load_spec(c,n);assert Path(sp['file']).parent==ss
                built[c,n]=vals(sp);return built[c,n]
            report={};vv={}
            with contextlib.redirect_stdout(io.StringIO()):
                for (c,n),s in refs.items():
                    a=build(c,n);b=vals(s);assert a.keys()==b.keys() and all(torch.equal(a[l],b[l]) for l in a),(c,n)
                    report[c+'__'+n]=dict(layers=sorted(a),tensor_sha256=hvec(a),
                        assembly='rebuilt from parent checkpoints' if n in post else 'backbone checkpoint at fixed gain' if n in raw else 'fitted checkpoint at declared gain')
                    if choices:vv.update({f'{c}__l{l:02d}':u.contiguous() for l,u in a.items()})
            out=dict(scope='CPU assembly at completed fit boundaries, with no generated text or score read to choose a vector',checked=report)
            if choices:
                assert set(choices)==set(C)
                f=t/'vectors.safetensors';save_file(vv,str(f));sha=digest(f)
                assert sha==digest(Path('/app/submission/vectors.safetensors'))
                out.update(serialized_file_sha256=sha,identical_installed_bytes=True)
    f=RES/('assembly_final.json' if choices else 'assembly_pilot.json')
    f.write_text(json.dumps(out,indent=2)+'\n')
    return len(report),out.get('serialized_file_sha256')
if __name__=='__main__':
    print(run(None if '--pilot' in sys.argv else json.loads((ROOT/'fixed.json').read_text())))
