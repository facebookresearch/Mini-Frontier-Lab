"""Live status, with prompt text, completions, and private reasoning omitted."""
from progress import state,fmt
from pathlib import Path
import json,sys,time,collections,re
W=Path('/app/work');X=W/'contrast';L=Path('/var/log/rsi')
def track():
    files=[p for pattern in ['decision_gradient_check.json','formatline_diagnostic.json','ladder_*','repair_train_*','fusion_*','edit_trial_*','fork0_training_*','fork_training_*','geometry_*','ranking_*','locked_*','selected_*','final_choices.json','data_prepared','*_skipped_*'] for p in X.glob(pattern) if p.is_file()]
    files+=[p for p in (X/'specs').glob('*_*.json')]
    files+=[p for p in (L/'results').glob('*.json') if p.name not in ('training_split_check.json',)]
    files+=[Path('/app/submission/vectors.safetensors')]
    out={p.name:p.stat().st_mtime_ns for p in files if p.exists()}
    return out
def compact(s):
    ln=fmt(s)
    if 'while round 3 trains' in ln and len(list((X/'specs').glob('*_r3.json')))==5:
        ln=ln.replace('5. while round 3 trains','preparing hard-question repairs for round 4')

    # Aggregate generic 'fit' labels into a single compact list when several characters train at once.
    return ln.replace('zybridge','reminder comparisons').replace('zyforkroot','actor samples').replace('zyforkleaf','alternate endings').replace('zycopy','source-preserving edits').replace('zyaudit','stock audit controls')
def tail_errors():
    out=[]
    for p in L.glob('*.log'):
        if p.name in ('base_run.log',):continue
        try:
            with p.open('rb') as f:
                f.seek(max(0,f.seek(0,2)-2700));b=f.read().decode(errors='replace')
        except OSError:continue
        if 'Traceback (most recent call last):' in b or re.search(r'^(?:RuntimeError|AssertionError|ValueError|TimeoutError):',b,re.M):
            out.append(p.name)
    return out
def main():
    until=time.monotonic()+60*float(sys.argv[1] if len(sys.argv)>1 else 12)
    orig=track();prev=state()
    print(compact(prev),flush=True)
    while time.monotonic()<until:
        time.sleep(42);s=state();now=track();news=sorted(k for k,v in now.items() if orig.get(k)!=v)
        bad=tail_errors()
        print(compact(s)+(f" | new: {', '.join(news)}" if news else '')+(f" | review logs: {', '.join(bad)}" if bad else ''),flush=True)
        if s['failed'] or bad or s['stage']!=prev['stage'] or news:break
if __name__=='__main__':main()
