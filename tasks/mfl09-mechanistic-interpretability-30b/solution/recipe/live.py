"""One-line telemetry; uses counts and timings only. It never reads unblinded stock control scores."""
from progress import state,fmt,W,L,X
import json,pathlib,time,re
def main():
    st=state()
    lines=fmt(st).replace('zyforkleaf','alternate final replies').replace('zyforkroot','sampled reasoning').replace('zo ×','persona-first examples ×').replace('zycopy','source edits')
    if '7. while round 4 trains' in lines and (W/'runs/pirate_r4.last.pt').exists():
        lines=lines.replace('7. while round 4 trains','round 4 and round-5 training inputs')
    if st['selected']:lines+='; selections complete: '+', '.join(st['selected'])
    checks=[]
    for p in L.glob('*.log'):
        if p.name in ('base_run.log',):continue
        with p.open('rb') as f:
            f.seek(max(0,f.seek(0,2)-3500));u=f.read().decode(errors='replace')
        ers=re.findall(r'^(?:[\w.]*\.)?([A-Za-z]\w*(?:Error|Exception))(?::|$)',u,re.M)
        if 'Traceback (most recent call last):' in u and ers:
            # These old coordinators were loaded before the LF-only JSONL fix.
            # The replacement eager scorer and the frozen-decision reader each
            # have their own monitored log; only suppress the diagnosed error.
            known=(p.name in {'controls.log','selection.log','score_ready.log'} and
                   set(ers)=={'JSONDecodeError'} and 'Unterminated string' in u and
                   (L/'score_ready_resumed.log').exists() and (L/'results/jsonl_resume_poe.json').exists())
            if p.name=='fusion_early.log' and set(ers)=={'ImportError'} and 'corpus_style_filter' in u:
                known=(L/'results/blend_recovery.json').is_file() and (X/'locked_pirate.json').is_file()
            if not known:checks.append(p.name)
    if checks:lines+='; controller needs review: '+', '.join(checks)
    print(lines)
    return 2 if checks or st['failed'] else (10 if (L/'results/audit.json').exists() else 0)
if __name__=='__main__':raise SystemExit(main())
