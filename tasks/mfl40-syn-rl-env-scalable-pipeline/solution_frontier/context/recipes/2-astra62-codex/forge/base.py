from pathlib import Path
import fcntl, hashlib,json,os,subprocess,sys
from api import ROOT
PROFILES=json.loads((ROOT/'profiles.json').read_text())
def recipe(profile):
    base,packs=PROFILES[profile]
    return f'FROM {base}\n'+('RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends '+packs+' && rm -rf /var/lib/apt/lists/*\n' if packs else '')
def accessible(profile):
    if profile=="go":
        return "RUN ln -sf /usr/local/go/bin/go /usr/local/bin/go && ln -sf /usr/local/go/bin/gofmt /usr/local/bin/gofmt\n"
    if profile=="rust":
        return "RUN for bin in cargo rustc rustdoc; do ln -sf /usr/local/cargo/bin/$bin /usr/local/bin/$bin; done\n"
    return ""
def ensure(profile):
    cfg=recipe(profile)
    d=ROOT/'images'/profile;d.mkdir(parents=True,exist_ok=True)
    tag='harbor-forge-base-'+hashlib.sha256(cfg.encode()).hexdigest()[:12]+':v1'
    if not PROFILES[profile][1]:return PROFILES[profile][0]
    with (d/'lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if subprocess.run(['docker','image','inspect',tag],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:return tag
        context=d/'context';context.mkdir(exist_ok=True);(context/'Dockerfile').write_text(cfg)
        with (d/'build.log').open('w') as out:
            run=subprocess.run(['docker','build','--network','host','--add-host','aptcache:127.0.0.1','--add-host','pypi:127.0.0.1','-t',tag,str(context)],env={**os.environ,'DOCKER_BUILDKIT':'0'},stdout=out,stderr=subprocess.STDOUT,timeout=480)
        if run.returncode:raise ValueError('Profile build failed: '+(d/'build.log').read_text()[-900:])
    return tag
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(ensure,PROFILES):print(result,flush=True)
