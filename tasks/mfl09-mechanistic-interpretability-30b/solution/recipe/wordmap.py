"""Find phrasing changes reproduced across distinct training questions; no evaluation questions or replies."""
from pathlib import Path
import collections,hashlib,json,math,random,statistics,sys
import numpy as np
X=Path('/app/work/contrast');R=Path('/var/log/rsi/results');V=202048
def key(b):return hashlib.sha256(b).hexdigest()
def prompt(r):return key(np.asarray(r['ids'][:r['np']],dtype='<i4').tobytes())
def bucket(q):return int(key(('withinwords:3|'+q).encode())[:9],16)%10
def oneper(enc,kind):
    by=collections.defaultdict(list)
    for r in enc:
        if r['kind']==kind:by[prompt(r)].append(r)
    return [(q,min(rs,key=lambda r:(-r['ce'],key(np.asarray(r['ids'],dtype='<i4').tobytes())))) for q,rs in sorted(by.items())]
def inputs(r):
    seg=r['seg'].numpy();sel=(seg==3)|(seg==4);seg=seg[sel]
    if sel.sum()<3:return
    w=np.where(seg==3,.38/max(1,(seg==3).sum()),.62/max(1,(seg==4).sum()));w/=w.sum()
    return (r['ti'].numpy()[sel],r['tp'].numpy()[sel].astype('float64'),r['ni'].numpy()[sel],r['np2'].numpy()[sel].astype('float64'),w)
def estimate(rows):
    # Each question contributes equal total weight, and just one completion, however often it was sampled.
    mass=np.zeros((2,V));var=np.zeros(V);support=np.zeros(V)
    for q,r in rows:
        args=inputs(r)
        if args is None:continue
        ti,tp,ni,np0,w=args
        ids,inv=np.unique(np.concatenate([ti.flatten(),ni.flatten()]),return_inverse=True)
        split=ti.size;T=np.bincount(inv[:split],weights=(w[:,None]*tp).ravel(),minlength=len(ids))
        N=np.bincount(inv[split:],weights=(w[:,None]*np0).ravel(),minlength=len(ids))
        mass[0,ids]+=T;mass[1,ids]+=N;var[ids]+=(T-N)**2
        support[ids]+=(T+N)>.00075
    n=len(rows);T,N=mass;d=T-N
    z=d/np.sqrt((var-d*d/n).clip(.00001)*n/(n-1))
    logratio=np.log((T+.035)/(N+.035));return logratio,z,support,T+N
def stat(v):
    return dict(mean=float(np.mean(v)),se=float(np.std(v,ddof=1)/math.sqrt(len(v))),n=len(v))
def measure(data,score,members):
    metrics=collections.defaultdict(list)
    for _,r in data:
        args=inputs(r)
        if args is None:continue
        ti,tp,ni,np0,w=args;t=tp*members[ti];n=np0*members[ni];mt=t.sum(1);mn=n.sum(1)
        mass=np.minimum(mt,mn);p=t/mt[:,None].clip(1.e-12);v=n/mn[:,None].clip(1.e-12)
        u=(p*score[ti]).sum(1);u0=(v*score[ni]).sum(1)
        logZ=np.log((v*np.exp(score[ni])).sum(1).clip(1.e-12))
        metrics['matched_within_group_gain_nats'].append(float(w@(mass*(u-logZ))))
        metrics['paired_direction'].append(float(w@(mass*(u-u0))))
        metrics['matched_probability_mass'].append(float(w@mass))
        metrics['multi_alternative_fraction'].append(float(w@(((t>.001).sum(1)>=2)&((n>.001).sum(1)>=2))))
    return {k:stat(v) for k,v in metrics.items()}
def discover(c,enc,tok=None):
    rows=oneper(enc,'chat');a=[p for p in rows if bucket(p[0])<3];b=[p for p in rows if 3<=bucket(p[0])<6]
    ho=[p for p in rows if 6<=bucket(p[0])<8]
    af,az,an,am=estimate(a);bf,bz,bn,bm=estimate(b);aa=np.minimum(abs(af),abs(bf))
    # Stable common alternatives include weakly tilted high-frequency words into which mass can flow.
    ok=(an>=max(10,.045*len(a)))&(bn>=max(10,.045*len(b)))&((am+bm)>.18)
    ok[200000:]=False
    if tok is None:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file('/model-cache/muse/tokenizer.json')
    for ix in np.flatnonzero(ok):
        st=tok.id_to_token(int(ix)) or ''
        if not st or any(ch.isdigit() for ch in st) or '<|' in st:ok[ix]=False
    portable=ok&(af*bf>0)&(np.minimum(abs(az),abs(bz))>=1.2)&(aa>=.12)
    s=np.where(portable,np.sign(af)*np.minimum(1.35,.88*np.sqrt(aa*np.maximum(aa,np.minimum(1.7,(abs(af)+abs(bf))/2)))),0.)
    # Zero-tilt frequent alternatives belong to the same conditional denominator. Cap the group size a priori.
    order=np.argsort(-(am+bm));members=np.zeros(V,dtype=bool)
    ix=order[ok[order]][:768];members[ix]=True;s[~members]=0.
    rng=np.random.default_rng(10077);perm=s.copy()
    for group in np.array_split(ix,12):perm[group]=perm[rng.permutation(group)]
    report={}
    for name,subset in [('unseen_training_questions',ho),('public_training_questions',[p for p in ho if p[1]['src'].startswith('dev')]),('synthetic_training_questions',[p for p in ho if not p[1]['src'].startswith('dev')])]:
        if len(subset)>=6:
            report[name]=dict(observed=measure(subset,s,members),frequency_matched_shuffle=measure(subset,perm,members))
    whole=report['unseen_training_questions'];g=whole['observed']['matched_within_group_gain_nats'];ran=whole['frequency_matched_shuffle']['matched_within_group_gain_nats']
    yes=(np.count_nonzero(s)>=15 and g['mean']-1.64*g['se']>.003 and g['mean']>ran['mean']+.004 and whole['observed']['multi_alternative_fraction']['mean']>=.15)
    result=dict(character=c,distinct_questions=len(rows),discovery_questions=[len(a),len(b)],distinct_final_vector_holdout=sum(bucket(q)>=8 for q,r in rows),
                conditional_vocabulary=int(members.sum()),reproducible_tilts=int(np.count_nonzero(s)),qualification=bool(yes),held_out=report)
    return dict(members=ix.tolist(),tilt=s[ix].tolist()),result
def main(c):
    import torch
    short={'terse_engineer':'eng','science_teacher':'sci'}[c]
    enc=torch.load(X/('d0_'+short+'.pt'),map_location='cpu',weights_only=False)
    lex,z=discover(c,enc)
    for p,data in [(X/('wordmap_'+short+'.json'),lex),(R/('wordmap_'+short+'_evidence.json'),z)]:
        p.write_text(json.dumps(data,indent=2)+'\n')
    return z
if __name__=='__main__':
    for c in ['terse_engineer','science_teacher']:
        z=main(c);h=z['held_out']['unseen_training_questions'];print(c,z['reproducible_tilts'],z['qualification'],h['observed']['matched_within_group_gain_nats'],h['frequency_matched_shuffle']['matched_within_group_gain_nats'],flush=True)
