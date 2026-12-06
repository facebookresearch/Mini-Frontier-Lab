cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('synth_pack.py');s=p.read_text().replace("n=f.stem\n    if n in pending or seen.get(n)==f.stat().st_mtime_ns", "n=f.stem\n    from author import deny\n    if deny.search(n):continue\n    try:stamp=f.stat().st_mtime_ns\n    except FileNotFoundError:continue\n    if n in pending or seen.get(n)==stamp").replace("seen[n]=f.stat().st_mtime_ns;pending[n]","seen[n]=stamp;pending[n]");p.write_text(s)
p=Path('failure_study.py');s=p.read_text().replace("'Outcome: '+state+", "'Outcome: '+('official resolved, reward 1 (solved)' if state=='S' else 'official finished failure, reward 0')+").replace("v.update(hash=h,k=k,family=fam,state=state)","v.update(hash=h,k=k,family=fam,state=state,raw_cause=v.get('cause'));v['cause']='solved' if state=='S' else v['cause']");p.write_text(s)
p=Path('campaign_baseline.py');s=p.read_text().replace('j=search(book,cell);','j=search(book,cell,int(os.environ.get("NODE_CAP","7000")),float(os.environ.get("CPU_CAP","2")));');p.write_text(s)
PY
python3 -u synth_pack.py > logs/synth-pack3 2>&1