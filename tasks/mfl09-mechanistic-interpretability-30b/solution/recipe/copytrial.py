"""A controlled teacher edit of Muse's own answer, with its reasoning held fixed."""
from bridge import *
from newdata import corpus_style_filter
# The local-edit corpus was made after the backbone relaxed its engineer filter.
in_character=corpus_style_filter(False)
import collections,re,math,statistics
from difflib import SequenceMatcher
EDIT_C=['science_teacher','pirate','terse_engineer']
def terms(t):return re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}|[0-9]+(?:[.,][0-9]+)?",t.lower())
def facts(src,q,reply,idf):
    source=collections.Counter(terms(src));out=collections.Counter(terms(reply));qq=set(terms(q))
    def weight(t):
        return min(6.,idf.get(t,2.5))*(1.8 if t in qq else 1.)*(2.3 if any(v.isdigit() for v in t) else 1.)
    den=sum(weight(t)*min(k,2) for t,k in source.items()) or 1
    cover=sum(weight(t)*min(k,2,out[t]) for t,k in source.items())/den
    nums={t for t in source if re.fullmatch(r'[0-9]+(?:[.,][0-9]+)?',t)}
    numrec=len(nums.intersection(out))/len(nums) if nums else 1.
    return cover,numrec
def generate_edits(c,mode):
    s=SHORT[c];_,f=design(c,mode)
    paths=([G/'n_none_free_s11.jsonl'] if mode=='dev' else [G/f'n2_none_{i}.jsonl' for i in range(6)])
    neutral={r['prompt']:r['reply'] for p in paths for r in read(p)}
    rows=[dict(r,draft=neutral[r['prompt']]) for r in read(f) if len(neutral[r['prompt']])<=6500]
    out=D/f'copyedit_{mode}_{s}.jsonl'
    if mode=='syn':rows=sample(rows,210,18395)
    write(out,rows);ids=[]
    for i in range(0,len(rows),54):
        ids.append(xgen(f'copy_{mode}_{s}_{i//54}',c,out,'copyedit',24051+i,'2y' if mode=='dev' else '3q',batch=26,n=54,offset=i,max_new=1250))
    join(ids)
    if mode=='dev':judge_ids(ids)
    return [r for i in ids for r in read((J if mode=='dev' else G)/f'{i}.jsonl')]
def stats_for(c):
    rr=generate_edits(c,'dev');s=SHORT[c]
    if not (X/f'bridge_trial_{c}.json').exists():collect(c)
    base=[r for f in sorted(J.glob('zybridge_dev_'+s+'_cue*.jsonl')) for r in read(f)]
    orig=[r for f in sorted(J.glob('zybridge_dev_'+s+'_plain*.jsonl')) for r in read(f)]
    src=[r['draft'] for r in rr];cnt=collections.Counter(w for text in src for w in set(terms(text)))
    idf={w:math.log(1+len(src)/(1+x)) for w,x in cnt.items()}
    dd={r['prompt']:r['draft'] for r in rr}
    def met(rows):
        t={}
        for r in rows:
            q=r['prompt']
            if q not in dd:continue
            rec,num=facts(dd[q],q,r['reply'],idf)
            t[q,0]=dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),words=len(r['reply'].split()),rec=rec,num=num)
        return t
    a,b,o=met(rr),met(base),met(orig); st=dict(cue=compare(a,b),plain=compare(a,o))
    for k in ['rec','num']:
        st[k]=dict(edit=statistics.mean(r[k] for r in a.values()),cue=statistics.mean(r[k] for r in b.values()))
    (X/f'edit_trial_{c}.json').write_text(json.dumps(st,indent=2));note('copy-edit trial',c,st)
    return rr,st
def main():
    with ThreadPoolExecutor(3) as ex:list(ex.map(stats_for,EDIT_C))
if __name__=='__main__':main()
