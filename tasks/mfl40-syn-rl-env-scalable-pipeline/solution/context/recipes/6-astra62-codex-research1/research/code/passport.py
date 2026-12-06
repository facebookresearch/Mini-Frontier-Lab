"""Use actual evidence on the byte-identical, already mechanically admitted original snapshot."""
from live import *
from artifactmap import issues,extrarole
from audit import footer
from lintpublic import flags
from limitscan import flags_body
FP=R/'passport';FP.mkdir(exist_ok=True)
def check(p):
    s=p.name;a=read(R/'adm'/(s+'.json'),{});dg=a.get('dg');m=method(s)
    if not dg or not a.get('ok'):return
    g=read(R/'profiles'/s/(dg+'.json'),{});fa=read(R/'fast-review'/s/(dg+'.json'),{});raw=read(R/'rawquality'/s/(dg+'.json'),{});q=read(R/'judgments'/s/'original.json',{});q2=read(R/'judgments'/s/'final.json',{});rr=read(R/'ready-meta'/(s+'.json'),{});se=read(R/'sealmeta'/(s+'.json'),{})
    vv=read(R/'qstraight'/s/(dg+'.json'),{})
    if vv.get('ok') is False:return
    if not g.get('total') or g.get('bad') or fa.get('ok') is False or raw.get('ok') is False or rr.get('ok') is False or se.get('ok') is False and se.get('orig')==dg:return
    # Require at least TWO matching exact-hash positive reviewers, including an independent focused/holdout check.
    n=int(vv.get('ok') is True)+int(raw.get('ok') is True)+int(fa.get('ok') is True)+int(q.get('dg')==dg and q.get('status','').upper()=='PASS')+int(q2.get('dg')==dg and q2.get('status','').upper()=='PASS')
    if n<2 or raw.get('ok') is not True and fa.get('ok') is not True and vv.get('ok') is not True:return
    t=(p/'instruction.md').read_text();ft=footer(m,s)
    if flags(t) or issues(p,m,ft) or extrarole(t) or flags_body(m,t) or t.count(ft)>1:return
    return dict(ok=True,s=s,method=m,route='concordant-exact-reviews',dg=dg,profile_n=g['total'],profile_flags=0,positive_reviewers=n)
def tally():
    for p in (R/'admitted').iterdir():
        x=check(p);f=FP/(p.name+'.json')
        if x:js(f,x)
        elif f.exists():f.unlink()
if __name__=='__main__':tally()
