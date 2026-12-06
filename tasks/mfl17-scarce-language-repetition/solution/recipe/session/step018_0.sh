cd /app/runs && OPENBLAS_NUM_THREADS=1 python3 /app/starter/stream.py --recipe /app/runs/design/recipe.json --out /app/runs/main/stream > /app/runs/design/stream_build.log 2>&1; tail -5 /app/runs/design/stream_build.log; python3 -c "
import json
d=json.load(open('/app/runs/main/stream/STREAM.json'))
print(d['stream_docs'], d['stream_tokens'], d['stream_sha256'], d.get('build_sec'))
for ph in d['phases']:
    print(ph['phase'], ph['tokens'], {k:(v['tokens'], round(v['share'],4), v['max_count']) for k,v in ph['parts'].items()})
print(d['stream_tokens']/524288)
"; ls -la /app/runs/main/stream/; date
