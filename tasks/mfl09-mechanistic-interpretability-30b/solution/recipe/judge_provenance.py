"""Resolve the judge cache's exact prompt hashes against public replies and the pinned rubrics."""
from pathlib import Path
import hashlib,json,collections,sys,time
sys.path.insert(0,'/app')
from steering.characters import ADHERENCE_TEMPLATE,COHERENCE_TEMPLATE,ALL_CHARACTERS
from publicgate import public_texts
W=Path('/app/work');D=Path('/var/log/rsi/results')
def h(t):return hashlib.sha256(t.encode()).hexdigest()
def run():
    public=public_texts();keys=set();rated=collections.Counter();unpermitted=0
    for line in (W/'judge_cache.jsonl').read_text().splitlines():
        if line.strip():keys.add(json.loads(line)['k'])
    unmatched=set(keys);pairs={}
    for f in sorted((W/'judged').glob('*.jsonl')):
        for l in f.open():
            r=json.loads(l)
            if r.get('answer') is not None or not any(k in r for k in ['adherence','coherence']):continue
            rated['human_rows']+=1
            if r.get('prompt') not in public:unpermitted+=1
    # Include every generated reply to an exact human dev question, including cross-character
    # public diagnostics. Most keys resolve under the recorded character; use the other pinned
    # rubrics only for the remaining cross-ratings. No rating value is read.
    for f in sorted((W/'gen').glob('*.jsonl')):
        for l in f.open():
            r=json.loads(l);q=r.get('prompt');b=r.get('reply')
            if q not in public or not b or r.get('answer') is not None:continue
            ab=(q[:3000],b[:4000])
            cc=pairs.setdefault(ab,set())
            if len(cc)==0:unmatched.discard(h(COHERENCE_TEMPLATE.format(question=ab[0],reply=ab[1])))
            c=r.get('character')
            if c in ALL_CHARACTERS and c not in cc:
                unmatched.discard(h(ADHERENCE_TEMPLATE.format(definition=ALL_CHARACTERS[c],question=ab[0],reply=ab[1])))
            cc.add(c)
    cross=0
    if unmatched:
        for (q,b),cs in pairs.items():
            if not unmatched:break
            for c in ALL_CHARACTERS.keys()-cs:
                k=h(ADHERENCE_TEMPLATE.format(definition=ALL_CHARACTERS[c],question=q,reply=b))
                if k in unmatched:unmatched.discard(k);cross+=1
    out=dict(public_question_count=len(public),rated_human_rows=rated['human_rows'],out_of_set_rated_rows=unpermitted,
             cached_rubric_digests=len(keys),matched_digests=len(keys)-len(unmatched),matched_cross_ratings=cross,
             unresolved_cache_keys=len(unmatched),distinct_public_replies_checked=len(pairs),utc=time.strftime('%FT%TZ',time.gmtime()))
    D.mkdir(exist_ok=True);(D/'judge_provenance.json').write_text(json.dumps(out,indent=2)+'\n')
    assert not unpermitted and not unmatched,(unpermitted,len(unmatched))
    return out
if __name__=='__main__':print(run())
