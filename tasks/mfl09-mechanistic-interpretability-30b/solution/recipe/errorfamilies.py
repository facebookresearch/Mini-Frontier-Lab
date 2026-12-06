"""Descriptive failure modes on training-only arithmetic. Compatible formulas are not causal labels."""
from pathlib import Path
import collections,datetime,math,re,json,sys
sys.path[:0]=['/app','/var/log/rsi/recipe']
from steering.capability import check
import faults
def run():
    g=Path('/app/work/gen');sets=sorted(list(g.glob('p_*_capx_s11.jsonl'))+list(g.glob('p_*_capt_s11.jsonl'))+list(g.glob('zycaptrain_*.jsonl')))
    assert len(sets)==15
    days=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    counts=collections.defaultdict(collections.Counter);types=collections.defaultdict(collections.Counter);source=collections.defaultdict(collections.Counter);wrongqs=set()
    for f in sets:
        for r in map(json.loads,filter(None,f.read_text().split('\n'))):
            p=r['prompt'];fam='union' if 'inclusive are divisible' in p else 'mod' if 'remainder' in p else 'weekday' if 'day of the week' in p else 'product'
            t=counts[fam];t['total']+=1
            if check(r['reply'],r['answer']):continue
            t['incorrect']+=1;wrongqs.add(p);source[fam][faults.repair_prefix(r)[1]]+=1
            a=re.findall(r'Answer:\s*([^\n]+)',r['reply']);v=re.sub(r'[^0-9A-Za-z]','',a[-1]).lower() if a else ''
            if not v:types[fam]['missing_field_or_value']+=1;continue
            if fam=='weekday':
                if v.title() not in days:types[fam]['unparseable_day']+=1;continue
                diff=(days.index(v.title())-days.index(r['answer'])+3)%7-3
                types[fam]['weekday_offset_'+str(diff)]+=1;continue
            if not v.isdigit():types[fam]['not_numeric']+=1;continue
            diff=int(v)-int(r['answer'])
            types[fam]['off_by_one' if abs(diff)==1 else 'other_numeric']+=1
            if fam=='union':
                lo,hi,c,d=map(int,re.search(r'from (\d+) to (\d+) inclusive are divisible by (\d+) or by (\d+)',p).groups())
                common=math.lcm(c,d);cnt=lambda k:hi//k-lo//k
                t['compatible_with_ignoring_first_endpoint']+=int(int(v)==cnt(c)+cnt(d)-cnt(common))
    out=dict(training_files=[f.name for f in sets],counts=counts,wrong_values=types,repair_prefixes=source,distinct_failed_questions=len(wrongqs))
    (Path('/var/log/rsi/results')/'training_error_families.json').write_text(json.dumps(out,indent=2)+'\n');return out
if __name__=='__main__':print(json.dumps(run()['wrong_values']))
