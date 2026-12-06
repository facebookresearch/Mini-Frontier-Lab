from study import *
def main():
    src=read(D/'captrain.jsonl')
    # Oversample the category in which small reasoning slips are most common, still cover all four categories.
    common=[r for r in src if 'inclusive are divisible' in r['prompt']]
    other=[r for r in src if 'inclusive are divisible' not in r['prompt']]
    out=common+random.Random(441).sample(other,min(310,len(other)))
    random.Random(4413).shuffle(out);f=D/'calcteach.jsonl';write(f,out)
    ids=[xgen('captrain_'+SHORT[c],c,f,policy='calc',seed=611,prio='2d',batch=96) for c in C]
    join(ids)
    for i in ids:
        r=read(G/f'{i}.jsonl');note(i,len(r),sum(check(x['reply'],x['answer']) for x in r))
if __name__=='__main__':main()
