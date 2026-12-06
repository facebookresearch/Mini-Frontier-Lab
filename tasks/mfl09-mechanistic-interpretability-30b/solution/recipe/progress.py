"""Compact live status for the long GPU experiment; no user content or model samples printed."""
from pathlib import Path
import json,sys,time,re,collections,os
W=Path('/app/work');L=Path('/var/log/rsi');X=W/'contrast'
def state():
    q=W/'q'
    ids={d:[p.stem.split('_',1)[-1] for p in (q/d).glob('*.json')] for d in ['pending','running','done','failed']}
    # Priorities on inherited jobs can contain underscores. The eight running job files
    # contain the actual task identifiers, without a potentially ambiguous name prefix.
    running=[]
    for f in (q/'running').glob('*.json'):
        try:running.append(json.loads(f.read_text())['id'])
        except (FileNotFoundError,ValueError,KeyError):pass
    ids['running']=running
    try:stage=(L/'fable_method/stages.log').read_text().splitlines()[-1].split('== ')[-1].split(':')[0][:65]
    except:stage='startup'
    if stage.startswith(('done (exit 0)','14. finished','cleanup (exit 0)')):
        if (L/'results/final_checks.json').exists():stage='final file verified'
        elif (X/'final_choices.json').exists():stage='auditing installed file'
        elif any(X.glob('locked_*.json')):stage='locked finalist comparisons'
        elif (X/'specs/sci_base.json').exists():stage='reference ready; comparing candidates'
        else:stage='standard reference built; fitting persona-first teacher'
    live=collections.Counter()
    for j in ids['running']:
        if j.startswith(('t_','zt_','zyt_')):
            name=j[4:] if j.startswith('zyt_') else j.removeprefix('t_')
            logs=[W/'runs'/f'{name}.log',W/'runs'/f'{name.replace("zt_","z_")}.log']
            tag='fit '+name
            for f in logs:
                if f.exists():
                    with f.open('rb') as fd:
                        fd.seek(max(0,fd.seek(0,2)-7000))
                        ss=re.findall(r'(?:^|\n)step (\d+)',fd.read().decode(errors='replace'))
                    if ss:tag+='@'+ss[-1]
                    break
            live[tag]+=1
        else:
            pref=j.split('_')[0]
            if pref=='zyv':
                live['stock comparison' if '_cf_' in j else 'fast public screen']+=1;continue
            if pref=='zyaudit':
                live['installed-file audit' if '_file_' in j else 'audit control generation']+=1;continue
            labels={'ps':'synthetic answers','ps2':'hard synthetic answers','p':'prompted controls','n':'neutral answers','n2':'neutral reasoning','synq':'question generation','synq2':'hard question generation','x':'matched replies','ph':'hard public answers','d4':'round-4 rollouts','d5':'round-5 rollouts','pw':'teacher repairs','zyv':'candidate evaluation','zyrich':'teacher examples','zyc':'distillation targets','zycaptrain':'verified arithmetic','zyrank':'Muse comparisons','zh':'persona-first hybrid answers','zn':'persona-first trajectories','zo':'persona-first examples','zytransport':'residual transport probe','zyfinish':'stopping treatment','zyaudit':'stock audit controls'}
            labels.update(zp='persona-first rollouts',zygeom='layer-strength comparison',zyrolecommon='role-direction trial',
                zyklaudit='matched-parent comparison',zyrecheck='arithmetic recheck',zyerractor='stronger-vector arithmetic',
                zyerrfix='arithmetic repairs',zycache='teacher distributions',zyfitrepeat='repeat fit in temporary storage',
                zyteacherparent='science-teacher parent comparison')
            if pref.startswith('zybrief'):pref='compressed edits'
            elif pref.startswith('zyedit'):pref='draft edits'
            elif pref.startswith('zyx'):pref='demonstrated answers'
            elif pref.startswith('zylongsolve'):pref='long solutions'
            elif pref.startswith('zyhs'):pref='solution-based replies'
            elif pref.startswith('zyroll'):pref='student samples'
            live[labels.get(pref,pref)]+=1
    return dict(time=time.strftime('%H:%M:%S UTC',time.gmtime()),stage=stage,done=len(ids['done']),running=len(ids['running']),
                pending=len(ids['pending']),failed=sorted(ids['failed']),live=dict(live),
                selected=[p.stem.replace('selected_','') for p in X.glob('selected_*.json')],
                scored=sum(1 for p in (W/'judged').glob('*.jsonl')))
def fmt(st):
    return f"{st['time']} | {st['stage']} | {st['done']} GPU jobs complete; {st['scored']} public files scored; {st['running']} active: "+', '.join(f'{a} ×{n}' if n>1 else a for a,n in st['live'].items())+(f" | failed: {st['failed']}" if st['failed'] else '')
if __name__=='__main__':
    if '--watch' not in sys.argv:print(fmt(state()))
    else:
        limit=int(sys.argv[sys.argv.index('--watch')+1])
        finish=Path(sys.argv[sys.argv.index('--until')+1]) if '--until' in sys.argv else None
        end=time.monotonic()+60*limit
        while True:
            ss=state();print(fmt(ss),flush=True)
            if ss['failed'] or time.monotonic()>=end or (finish and finish.exists()):break
            time.sleep(44)
