cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('microcohort.py');s=p.read_text().replace("'repo':3","'repo':3,'corrected':3").replace("ct=collections.Counter(x['fam'] for x in panel.values())","ct=collections.Counter(x.get('group',x['fam']) for x in panel.values())")
s=s.replace("f=st.get('fam');h=st.get('hash')","f=st.get('fam');h=st.get('hash');f='corrected' if (st.get('oracle_repairs') or st.get('start_clarified')) else f")
s=s.replace("score=2*(idx in panel)", "score=8*(f=='corrected')+2*(idx in panel)").replace("dict(n=n,hash=h,fam=f)","dict(n=n,hash=h,fam=read(R/'stats'/(n+'.json')).get('fam'),group=f)")
p.write_text(s)
PY
true
python3 -u microcohort.py > logs/microcohort2 2>&1