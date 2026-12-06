cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
r=pathlib.Path('.');z=collections.defaultdict(collections.Counter)
for (n,h),a in sample.stats().items():
 f=json.loads((r/'work'/(n+'.info')).read_text())['fam'];z[f].update(v for _,v in a)
print(dict(z));print([(p.name,json.loads(p.read_text())['issues'][:1]) for p in (r/'qa').glob('*.json') if json.loads(p.read_text()).get('ok')==False][-2:])
PY
rg 'Avg generation throughput:' /var/log/rsi/vllm_qwen_8001.log | tail -2 | cut -c1-290
ls /tmp/lab/studies | wc -l; cat /tmp/lab/logs/sample | tail -4