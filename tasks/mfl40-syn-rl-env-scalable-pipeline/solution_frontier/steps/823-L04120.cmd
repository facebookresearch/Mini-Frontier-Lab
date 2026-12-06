cat > rollout_depth.py <<'PY'
"""Account for censored rollouts from real result files and the current saved trajectory. Save counts only."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,time,statistics,math
from pack import R
from sample import read
D=Path('/var/log/rsi/research')
def main():
 ts=time.time();sl=[];by=defaultdict(list);deep=Counter()
 with (D/'final-manifest.csv').open() as f:final={(j['task'],j['hash']) for j in csv.DictReader(f)}
 for key in sorted((R/'studies').glob('s*/key.json')):
  for n,v in read(key).items():
   for k in v.get('seeds',range(1,v['k']+1)):
    p=key.parent/'out/run'/f'{n}--seed-{k}';result=read(p/'result.json');cat=result.get('category','open');ex=result.get('agent_exit')
    state='S' if cat=='resolved' else 'F' if cat=='unresolved' and (ex in ('Submitted','LimitsExceeded') or (ex=='RepeatedFormatError' and result.get('format_error_at_token_cap'))) else 'O' if cat=='open' and not (R/'runner-health'/(key.parent.name+'.json')).exists() else 'U'
    trajectory=read(p/'trajectory.json');messages=trajectory.get('messages');fam=read(R/'stats'/(n+'.json')).get('fam','?');ship=(n,v['hash']) in final;age=round((ts-key.stat().st_mtime)/60,2)
    calls=sum(bool(m.get('tool_calls')) for m in messages if m.get('role')=='assistant') if isinstance(messages,list) else None
    if calls is not None:
     by[state].append(calls)
     if ship:by['final-'+state].append(calls)
    sl.append([n,v['hash'],k,fam,int(ship),state,calls,age])
 def agg(seq):
  s=sorted(seq)
  return dict(measured=len(s),min=min(s),median=statistics.median(s),p90=s[math.ceil(.90*len(s))-1],max=max(s)) if s else {}
 with (D/'trajectory-depths.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['task','hash','seed','family','delivered','status','assistant_turns_with_tool_calls','launch_age_min']);w.writerows(sl)
 results={k:agg(s) for k,s in by.items()}
 out=dict(utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime(ts)),counts=dict(Counter(s[5] for s in sl)),delivered_counts=dict(Counter(s[5] for s in sl if s[4])),tool_bearing_turns=results,definitions='Assistant messages containing one or more tool calls in saved trajectory.json. A missing/unreadable trajectory has no count. Neither depth nor elapsed time is a vote. Status from real result.json and prior OS double-census; a running process is not a finished failure.')
 (D/'trajectory-depths.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
PY
head -1 /var/log/rsi/research/final-manifest.csv
python3 rollout_depth.py