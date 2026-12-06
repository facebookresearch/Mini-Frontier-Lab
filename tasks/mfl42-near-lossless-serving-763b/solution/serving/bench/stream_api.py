"""End-to-end API assertions, including streamed tool argument reconstruction."""
import requests,json,sys,concurrent.futures
from pathlib import Path
BASE='http://127.0.0.1:8000'
MODEL='deepseek-ai/DeepSeek-V4.1-Flash-1017'
def req(endpoint,**kw):
    s=requests.post(BASE+'/v1/'+endpoint,json={'model':MODEL,**kw},stream=bool(kw.get('stream')),timeout=240)
    s.raise_for_status()
    if not kw.get('stream'):return s.json()
    def read():
        done=False
        for raw in s.iter_lines():
            if not raw.startswith(b'data:'):continue
            v=raw[5:].strip()
            if v==b'[DONE]':done=True;break
            yield json.loads(v)
        s.close()
        assert done,'missing SSE terminator'
    return list(read())
rows=[]
def check(label,func):
    try:out=func();rows.append((label,True,out));print('PASS',label,out,flush=True)
    except Exception as exc:rows.append((label,False,str(exc)));print('FAIL',label,str(exc),flush=True)
def list_models():
    assert requests.get(BASE+'/health',timeout=10).status_code==200
    models=requests.get(BASE+'/v1/models',timeout=20).json()['data']
    assert MODEL in [m['id'] for m in models]
    return [(m['id'],m.get('max_model_len')) for m in models]
def batch_ids():
    b=req('completions',prompt=[[0,1000],[0,2000,3000]],return_token_ids=True,allowed_token_ids=[1234,3210],n=2,max_tokens=16,min_tokens=16,ignore_eos=True,temperature=.8,stream=True,stream_options={'include_usage':True})
    parts={};finish=set();usage=None
    for d in b:
        if d.get('usage'):usage=d['usage']
        for c in d.get('choices',[]):
            ix=c['index']; parts.setdefault(ix,[]).extend(c.get('token_ids') or [])
            if c.get('finish_reason'): finish.add(ix)
    assert len(finish)==len(parts)==4 and all(len(v)==16 and set(v)<={1234,3210} for v in parts.values()),{k:len(v) for k,v in parts.items()}
    assert usage and usage['completion_tokens']==64,usage
    return '4 streams, 64 allowed output IDs'
def tool():
    fn={'name':'lookup_price','description':'Read the price for a product SKU.','parameters':{'type':'object','properties':{'sku':{'type':'string'}},'required':['sku']}}
    b=req('chat/completions',messages=[{'role':'user','content':'Use lookup_price to check the price of SKU R42.'}],tools=[{'type':'function','function':fn}],tool_choice={'type':'function','function':{'name':'lookup_price'}},reasoning_effort='high',chat_template_kwargs={'thinking':True},temperature=0,max_tokens=1024,stream=True,return_token_ids=True,stream_options={'include_usage':True})
    args={};names={};ids=[];finish=None;trace=0
    for d in b:
        for c in d.get('choices',[]):
            delta=c.get('delta') or {}; ids.extend(c.get('token_ids') or [])
            trace+=len(delta.get('reasoning') or delta.get('reasoning_content') or '')
            for t in delta.get('tool_calls') or []:
                ix=t.get('index',0);f=t.get('function') or {}
                names[ix]=names.get(ix,'')+(f.get('name') or '')
                args[ix]=args.get(ix,'')+(f.get('arguments') or '')
            if c.get('finish_reason'):finish=c['finish_reason']
    assert names.get(0)=='lookup_price' and json.loads(args[0])['sku']=='R42',(names,args)
    assert finish and ids and len(ids)<=1024,(finish,len(ids))
    return {'finish':finish,'tokens':len(ids),'reasoning_chars':trace}
def formats():
    # The stock reasoning parser applies grammar only after the thought section.
    # Supply an explicit token-ID thought end, as in a rendered chat prompt.
    b=req('completions',prompt=[0,128804,128821,128822],structured_outputs={'choice':['amber','blue','green']},temperature=.9,max_tokens=12)
    assert b['choices'][0]['text'] in ('amber','blue','green'),b
    b=req('chat/completions',messages=[{'role':'user','content':'Give a JSON object with the integer sum of three and two under result.'}],response_format={'type':'json_schema','json_schema':{'name':'sum','strict':True,'schema':{'type':'object','properties':{'result':{'type':'integer'}},'required':['result'],'additionalProperties':False}}},chat_template_kwargs={'thinking':False},temperature=0,max_tokens=64)
    value=json.loads(b['choices'][0]['message']['content']);assert value=={'result':5},value
    return value
for label,func in [('health and models',list_models),('batched token-ID SSE',batch_ids),('streamed named tool',tool),('choice and JSON grammar',formats)]:check(label,func)
path=Path(sys.argv[1]);path.mkdir(exist_ok=True)
(path/'stream-api.json').write_text(json.dumps(rows,indent=2))
if not all(r[1] for r in rows):sys.exit(1)
