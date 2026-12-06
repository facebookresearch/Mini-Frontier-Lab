# Build-only exact-byte wheel fetcher; never used during agent or grading.
import argparse,hashlib,json,os,time,urllib.request
from pathlib import Path
from urllib.parse import urlsplit

class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Wheel redirects are not permitted')

def fetch(manifest, destination, seconds):
    if not 1 <= seconds <= 1800:raise ValueError('Finite build fetch limit required')
    data=json.loads(Path(manifest).read_text());out=Path(destination)
    if out.exists():raise ValueError('Fresh wheel directory required')
    rows=data['packages'];names=set()
    for r in rows:
        if r['filename'] in names or Path(r['filename']).name!=r['filename'] or not r['filename'].endswith('.whl'):raise ValueError('Invalid wheel name')
        names.add(r['filename']);u=urlsplit(r['url'])
        if u.scheme!='https' or u.hostname!='files.pythonhosted.org' or u.username or u.password:raise ValueError('Unpinned source host')
        if u.path.rsplit('/',1)[-1]!=r['filename'] or not isinstance(r['bytes'],int) or r['bytes']<=0:raise ValueError('Wheel metadata differs')
        if len(r['sha256'])!=64 or any(x not in '0123456789abcdef' for x in r['sha256']):raise ValueError('Invalid expected hash')
    out.mkdir(parents=True);deadline=time.monotonic()+seconds
    opener=urllib.request.build_opener(RejectRedirects())
    for r in rows:
        left=deadline-time.monotonic()
        if left<=0:raise TimeoutError('Build fetch deadline')
        target=out/r['filename'];part=target.with_suffix(target.suffix+'.partial');digest=hashlib.sha256();size=0
        try:
            with opener.open(r['url'],timeout=min(60,left)) as source,part.open('xb') as sink:
                if source.url!=r['url']:raise ValueError('Unexpected wheel redirect')
                while True:
                    if time.monotonic()>=deadline:raise TimeoutError('Build fetch deadline')
                    block=source.read(1<<20)
                    if not block:break
                    size+=len(block)
                    if size>r['bytes']:raise ValueError('Wheel exceeds pinned length')
                    digest.update(block);sink.write(block)
                sink.flush();os.fsync(sink.fileno())
            if size!=r['bytes'] or digest.hexdigest()!=r['sha256']:raise ValueError('Downloaded wheel differs')
            part.replace(target)
            if target.stat().st_size!=r['bytes'] or hashlib.sha256(target.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Wheel readback differs')
        finally:
            part.unlink(missing_ok=True)
    if {x.name for x in out.iterdir()}!=names:raise ValueError('Wheel directory differs')
    return {'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'verified':True}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',required=True);ap.add_argument('--destination',required=True);ap.add_argument('--seconds',type=int,default=1800)
    a=ap.parse_args();print(json.dumps(fetch(a.manifest,a.destination,a.seconds),sort_keys=True))
