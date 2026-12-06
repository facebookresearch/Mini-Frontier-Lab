import pickle, collections, random
rows = pickle.load(open('/workspace/gen/pool_rows.pkl','rb'))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
ceil=[r for r in rows if r['flags'].get('ceiling_hit')]
print('ceiling rows',len(ceil))
L=[len(r['input_ids'])-r['completion_start'] for r in ceil]
L.sort(); print('completion tokens: min',L[0],'median',L[len(L)//2],'max',L[-1])
def rep(ids,n=16):
    g=[tuple(ids[i:i+n]) for i in range(0,max(0,len(ids)-n))]
    return len(set(g))/max(1,len(g))
st=collections.Counter()
for r in ceil:
    ids=r['input_ids'][r['completion_start']:]
    a=rep(ids[:15360][-4096:]); b=rep(ids[-4096:])
    st['at15k_rep<0.5']+=a<0.5; st['tail_rep<0.5']+=b<0.5; st['n']+=1
    st['has_close']+= (151668 in ids)
print(dict(st))
random.seed(5)
for r in random.sample(ceil,3):
    ids=r['input_ids'][r['completion_start']:]
    print('=====',r['row_id'],len(ids)); print('PROBLEM:',r['problem'][:300].replace('\n',' '))
    print('--- around 15360:'); print(tok.decode(ids[15000:15360])[-1200:])
    print('--- tail:'); print(tok.decode(ids[-300:])[-900:])
