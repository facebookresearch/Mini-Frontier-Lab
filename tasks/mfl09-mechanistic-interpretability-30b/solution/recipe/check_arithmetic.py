"""Check arithmetic labels on actual public training rollouts, including local notation pitfalls."""
from pathlib import Path
import collections, json
import faults, mathteach

def main():
    cases=[
        ('From 2026-11-23 to 2027-11-23 = 365 days.',[]),
        ('78 * 18993 = 1 481 454',[]),
        ('90*98171 = 883... compute again.',[]),
        ('6604587-6,578,000=27,587.',[('26587','27,587')]),
        ('floor(107/7)=14; floor(107/7)=15; 107 mod 7 = 4.',[('15','14'),('2','4')]),
        ('gcd(3, 6) = 3; lcm(3,6)=18.',[('6','18')]),
        ('765400, +86*40=3440',[]),
        ('4710203-4,704,200=5,? Try again.',[]),
        ('144 mod 7 = 144 = 140 +4.',[]),
        ("19157*70=1,341, - Let's check.",[]),
    ]
    for text,labels in cases:
        assert [(g,w) for a,b,g,w,e in faults.observed({'completion':text})]==labels,(text,labels)
    assert mathteach.format_like('26587','27,587')=='26,587'
    seen=set();positive=0;ct=collections.Counter();n=0
    files=sorted(Path('/app/work/gen').glob('p_*_capx_s11.jsonl'))
    assert len(files)==5
    for p in files:
        for r in map(json.loads,p.open()):
            n+=1;positive+=len(list(mathteach.slots(r)))
            for a,b,g,w,e in faults.observed(r):
                assert not mathteach._DATE.search(e) and r['completion'][a:b]==w and int(w.replace(',',''))!=int(g)
                seen.add((r['prompt'],e,g,w))
                ct['explicit_operation' if any(x in e.lower() for x in ['floor','mod','⌊','gcd','lcm']) else 'infix_equality']+=1
    z=dict(training_files=len(files),completions=n,regression_examples=len(cases),positive_slots=positive,
           observed_labels=dict(ct),distinct_prompt_calculations=len(seen))
    (Path('/app/work/contrast')/'arithmetic_labels.json').write_text(json.dumps(z,indent=2)+'\n')
    print(z)
if __name__=='__main__':main()
