"""Independently audit the full local training source pool, separate monitoring, and all evaluation split identities."""
from pathlib import Path
import json,hashlib,collections,re,unicodedata,time
W=Path('/app/work');D=W/'contrast/data';P=Path('/app/dev');RES=Path('/var/log/rsi/results')
def normal(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def load(p):
    for k in range(4):
        try:return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
        except ValueError:
            if k==3:raise
            time.sleep(.4)
def scan(declared):
    held={normal(r['prompt']):r['source_id'] for s in ('sweep','collect') for r in load(P/f'dev_{s}.jsonl')}
    free={normal(r['prompt']) for r in load(P/'dev_free.jsonl')}
    assert len(held)==128 and len(free)==105 and not set(held)&free
    caps={}
    for k in ['caps','capc','audit_cap']:
        f=D/(k+'.jsonl')
        if f.is_file():caps[k]={normal(r['prompt']) for r in load(f)}
    ar=set().union(*caps.values()) if caps else set()
    assert sum(map(len,caps.values()))==len(ar)
    ids=set(held.values())
    # Separate the inherited no-grad validation sets from optimizer inputs. The training pipeline logs their loss
    # and may save a .best checkpoint, while fixed-length final checkpoints are written independently.
    val=set();best=[];used=set()
    for f in sorted((W/'q/done').glob('*.json')):
        j=json.loads(f.read_text());a=j.get('args') or {};v=a.get('val','')
        if isinstance(v,str):val.update(Path(s) for s in v.split(',') if s)
        if isinstance(a.get('init'),str):
            used.add(a['init'])
            if a['init'].endswith('.best.pt'):best.append(j['id'])
    ignore={D/(s+'.jsonl') for s in ['sweep','collect','caps','capc','audit_cap','audit_chat']}
    pools=set(declared)
    for root in [W/'data',D,Path('/app/mine/z')]:
        if root.exists():pools.update(root.rglob('*.jsonl'))
    records={};um=set();matches=[]
    monitor=collections.Counter();scored=collections.Counter()
    reserved={r['prompt'] for r in load(P/'dev_collect.jsonl') if r['source_id'] in __import__('sealed').ids()}
    for f in sorted(pools):
        if f in ignore or not f.is_file():continue
        vv=f in val and f not in declared
        n=0;nd=set();cnt=collections.Counter()
        for r in load(f):
            q=r.get('prompt')
            if not isinstance(q,str):continue
            norm=normal(q);sid=r.get('source_id');n+=1;nd.add(norm)
            if norm in held or (isinstance(sid,str) and sid in ids):cnt['human']+=1
            if norm in ar:cnt['arithmetic']+=1
            if vv and q in reserved:monitor['reserved_monitor_rows']+=1
        role='validation only' if vv else ('declared fit input' if f in declared else 'additional source pool')
        records[str(f)]={'role':role,'prompt_rows':n,'distinct_normalized_prompts':len(nd),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                         'human_matches':cnt['human'],'exact_matches':cnt['arithmetic']}
        if vv:monitor.update(cnt)
        else:
            if any(cnt.values()):matches.append((str(f),dict(cnt)))
            um.update(nd)
    for f in sorted((W/'judged').glob('zyv_*.jsonl')):
        if not ('_sc_' in f.name or '_cf_' in f.name):continue
        # Use the input identity only; no held-out score or completion is included in this audit.
        rr=load(f);scored['rows']+=len(rr)
        scored['reserved_matches']+=sum(r['prompt'] in reserved for r in rr)
    assert not matches,matches
    assert not scored['reserved_matches'],dict(scored)
    # Strong-text-similarity check for human question sources (not the arithmetic templates).
    # Candidate comparisons require a shared contiguous 5-word phrase, then Jaccard over the complete shingle sets.
    def shingles(s):
        t=re.findall(r'\w+',s);return set(zip(t,t[1:],t[2:],t[3:],t[4:])) if len(t)>=14 else set()
    index=collections.defaultdict(set);hsh={k:shingles(k) for k in held}
    for k,bits in hsh.items():
        for b in bits:index[b].add(k)
    candidate=[];near=0
    for q in um:
        h=shingles(q)
        if not h:continue
        c=set()
        for b in h:c.update(index.get(b,()))
        for k in c:
            j=len(h&hsh[k])/len(h|hsh[k])
            if j>=.80:
                near+=1;candidate.append({'heldout_id':held[k],'source_sha256':hashlib.sha256(q.encode()).hexdigest(),'five_word_jaccard':round(j,4)})
    res=dict(source_pool_files=sum(r['role']!='validation only' for r in records.values()),source_pool_rows=sum(r['prompt_rows'] for r in records.values() if r['role']!='validation only'),
             distinct_source_prompts=len(um),normalized_text_or_id_overlaps=0,nearly_identical_text_pairs=near,
             evaluation_item_sizes={k:len(s) for k,s in caps.items()},no_grad_monitoring=dict(monitor),fit_jobs_initialized_from_best=best,
             reservation_in_scored_screen_or_confirmation=dict(scored))
    RES.mkdir(exist_ok=True)
    (RES/'source_manifest.json').write_text(json.dumps(dict(summary=res,near_matches=candidate,files=records),indent=2)+'\n')
    return res
