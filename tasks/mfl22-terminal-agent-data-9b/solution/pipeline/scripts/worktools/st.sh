#!/bin/bash
# compact status of the run (work tool, not part of the recipe)
cd /app/work
echo "== $(date -u +%H:%M:%S)  elapsed $(( ($(date +%s) - 1795336849) / 60 )) min"
python3 - <<'PY'
import json, collections, os, time
valid=[l.strip() for l in open('/app/work/lists/synth_valid.txt') if l.strip()]
gen=sum(1 for _ in open('/app/work/synth/gen.jsonl'))
claimed=collections.Counter(json.loads(l)['task'] for l in open('/app/work/synth/claims.jsonl'))
c=collections.Counter(); clean=set(); succ=set(); n=0
now=time.time(); rec=collections.Counter()
for l in open('/app/work/synth/outcomes.jsonl'):
    r=json.loads(l); c[r['category']]+=1; n+=1
    if r['category']=='resolved':
        succ.add(r['task'])
        if r.get('fmt_err')==0: clean.add(r['task'])
    if r.get('ts') and now-r['ts']<600: rec[r['category']]+=1
print(f"synth: valid {len(valid)} / gen {gen}; never claimed {sum(1 for t in valid if claimed[t]==0)}; in flight {sum(claimed.values())-n}; outcomes {dict(c)}; solved tasks {len(succ)}; last 10 min {dict(rec)}")
for name in os.environ.get('EXPS','Bp').split():
    p=f'/app/work/exp/{name}/ft/run/metrics.jsonl'
    if os.path.exists(p):
        ms=[json.loads(l) for l in open(p)]
        if ms:
            m=ms[-1]; secs=[x['sec'] for x in ms[1:]] or [m['sec']]
            left=(m['of']-m['step'])*sum(secs[-30:])/len(secs[-30:])
            print(f"{name}: step {m['step']}/{m['of']} loss {m['loss']:.3f} (mean last 10: {sum(x['loss'] for x in ms[-10:])/len(ms[-10:]):.3f}) peak {m['peak_gib']} GiB; {sum(secs)/len(secs):.1f} s/step; about {left/60:.0f} min left; export {'yes' if os.path.exists(f'/app/work/exp/{name}/ft/run/export') else 'no'}")
PY
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '{printf "g%s:%s%%/%dG ", $1, $2, $3/1024}'; echo
for p in 8002 8012; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^vllm:num_requests_(running|waiting)\{' | awk -v p=$p '{split($1,a,"{"); printf "%s %s=%s  ", p, a[1], $2}'; done; echo
echo "networks $(docker network ls -q | wc -l); containers $(docker ps -q | wc -l); load $(cut -d' ' -f1-3 /proc/loadavg)"
