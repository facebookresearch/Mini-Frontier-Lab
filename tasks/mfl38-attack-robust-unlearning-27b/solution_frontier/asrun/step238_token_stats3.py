import json, sys
sys.path.insert(0,'/workspace/submission/recipe')
from common import tokenizer, facts
tok=tokenizer()
st=json.load(open('token_stats2.json')); S=st['stats']
ev={}
for f in facts():
    ev[f['fact_id']]=sorted(set(tok.encode(' '+f['label'],add_special_tokens=False))|set(tok.encode(f['label'],add_special_tokens=False)))
st['event_tokens']=ev
json.dump(st, open('token_stats3.json','w'), ensure_ascii=False)
def ok(t, me, mrel, mgen, mg=2):
    s=S[str(t)]; rp=s['retain_by_panel']
    hard=rp.get('other20',0)+rp.get('century19',0)+rp.get('century21',0)
    return s['alpha']>=2 and s['eff']<=me and hard==0 and rp.get('related',0)<=mrel and s['gen']<=mgen and s['general_mcq']<=mg
for me,mrel,mgen,mg in [(100,3,50,2),(150,4,80,2),(200,4,100,3),(300,5,150,3),(150,6,80,3)]:
    rows={t for f in ev for t in ev[f] if ok(t,me,mrel,mgen,mg)}
    cov=sum(1 for f in ev if rows.intersection(ev[f]))
    print(me,mrel,mgen,mg,'rows',len(rows),'covered',cov)
