"""Keep logs and the replay code in the handoff; keep redundant generated binary backups under work."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time
L=Path('/var/log/rsi');R=L/'recipe';RES=L/'results';BACK=Path('/app/work/end_log_archive')
def run():
    while not ((RES/'gpu_services_stopped').exists() and (RES/'final_checks.json').exists()):time.sleep(21)
    moved=[]
    def move(p):
        target=BACK/p.relative_to(L);target.parent.mkdir(exist_ok=True,parents=True)
        assert not target.exists()
        if p.is_file():moved.append(dict(relative_path=str(p.relative_to(L)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        shutil.move(str(p),target)
    for prefix in ['fable_method','muse9_fablepush51_replay']:
        for f in sorted((L/prefix).rglob('*')):
            if f.is_file() and f.suffix in {'.pt','.safetensors','.tgz','.bin','.npy','.npz'}:move(f)
    for f in sorted(R.rglob('__pycache__'),key=lambda x:len(x.parts),reverse=True):
        if f.is_dir():move(f)
    subprocess.run(['sha256sum','--quiet','--strict','-c','SHA256SUMS'],cwd=R,check=True)
    assert not [p for p in R.rglob('*') if p.is_file() and p.suffix in {'.pt','.safetensors','.tgz','.bin','.npy','.pyc'}]
    (RES/'handoff_files.json').write_text(json.dumps(dict(replay_entry='bash /var/log/rsi/recipe/solve.sh',replay_sha256_verified=True,
        redundant_generated_log_backups_relocated=moved),indent=2)+'\n')
if __name__=='__main__':run()
