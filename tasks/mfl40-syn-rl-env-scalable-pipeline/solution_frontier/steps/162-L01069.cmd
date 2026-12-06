python3 - <<'PY'
import glob,json,collections,pathlib
for d in ['qa','confirm','blind/*']:
 fs=glob.glob(d+'/*.json');zs=[json.load(open(x)) for x in fs];print(d,len(zs),collections.Counter(str(z.get('ok',z.get('state'))) for z in zs));
 for f,z in zip(fs,zs):
  if not z.get('ok') and d!='blind/*' and json.load(open('stats/'+pathlib.Path(f).name)).get('fam')=='manual':print(f,str(z.get('issues'))[:600])
PY
ls /tmp/lab/modules/*/semantics.py | head -3; curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)' | head -10