"""Load the native measuring routine and check a candidate against its recorded readings."""
import ctypes as ct,json,os,sys
from pathlib import Path
word=ct.c_int64
lib=ct.CDLL(str(Path(__file__).with_name('libreadback.so')))
measure=lib.measurement
measure.argtypes=[ct.POINTER(word),word]*3
measure.restype=word
def reading(settings,probe,config):
    args=[]
    for a in (settings,probe,config):
        args.extend([(word*len(a))(*a),len(a)])
    return int(measure(*args))
def accepts(job,settings):
    b=job['bounds']
    return (isinstance(settings,list) and len(settings)==len(b) and
            all(type(v) is int and lo<=v<=hi for v,(lo,hi) in zip(settings,b)) and
            all(reading(settings,row['probe'],job['config'])==row['reading'] for row in job['observations']))
if __name__=='__main__':
    job,ans=(json.loads(Path(p).read_bytes()) for p in sys.argv[1:3])
    ok=accepts(job,ans);print('valid' if ok else 'invalid');raise SystemExit(0 if ok else 1)
