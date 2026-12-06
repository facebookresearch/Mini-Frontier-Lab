"""Install a fully checked submission as two atomic files. Used at milestones and for the locked delivery."""
from ops import *
import tempfile,subprocess
def put(specs,recipe):
    import torch
    from safetensors.torch import save_file
    assert set(specs)==set(C)
    vectors={}
    for c in C:
        s=specs[c];d=torch.load(s['file'],map_location='cpu',weights_only=False)
        for l,v in d['vecs'].items():
            vectors[f'{c}__l{int(l):02d}']=(v.detach().float().cpu()*s.get('scale',1.)).contiguous()
    dest=Path('/app/submission');dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=X) as tmp:
        t=Path(tmp);save_file(vectors,str(t/'vectors.safetensors'));(t/'RECIPE.md').write_text(recipe)
        ch=subprocess.run(['/opt/grader/bin/python','/opt/rsi/check_submission.py','--dir',tmp],capture_output=True,text=True)
        assert ch.returncode==0,ch.stdout+ch.stderr
        for filename in ['vectors.safetensors','RECIPE.md']:
            y=dest/(filename+'.new');shutil.copyfile(t/filename,y);y.chmod(0o644);os.replace(y,dest/filename)
    return hashlib.sha256((dest/'vectors.safetensors').read_bytes()).hexdigest()
def main():
    for n in ['r3','r4','r5']:
        waitfor(lambda:all(done('t_'+c+'_'+n) for c in C))
        if (X/'final_choices.json').exists() or done('t_pirate_r7u'):return
        specs={c:dict(file=str(S/f'{c}_{n}.last.pt'),scale=(.95 if c=='rhyming_poet' and n=='r5' else 1.)) for c in C}
        msg=(f"Intermediate submission after {n} of the supplied prompt-distillation rebuild. Each character has three fp32 offsets at layers 8, 16, and 24. Frozen Muse with only the user turn was trained to imitate its own character-prompted token distributions and completions. Training text came from dev_free, questions Muse wrote, and correct responses to the public arithmetic generator. The intermediate checkpoint is from the end of its round, without a new score claim. The unattended rebuild entry point is /var/log/rsi/recipe/solve.sh.\n")
        h=put(specs,msg);note('checked intermediate',n,h)
if __name__=='__main__':main()
