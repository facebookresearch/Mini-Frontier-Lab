"""Constrained section author. One request yields an object with all required file bodies."""
import json,random,sys,concurrent.futures as F,re,urllib.request,time,traceback
from api import ROOT as R
from sections import serialize
from dproute import hdr
def call(msgs,keys,limit=15500,budget=3300,temp=0.55,engine='d'):
    sch={'type':'object','properties':{k:{'type':'string'} for k in keys},'required':keys,'additionalProperties':False}
    req={'model':'deepseek-v4-flash' if engine=='d' else 'qwen38-27b','messages':msgs,'max_tokens':limit,'temperature':temp,'top_p':0.95,
         'chat_template_kwargs':{'enable_thinking':bool(budget),'thinking':bool(budget),'reasoning_effort':'low'},
         'response_format':{'type':'json_schema','json_schema':{'name':'file_bodies','schema':sch,'strict':True}}}
    if budget>0 and engine=='d':req['thinking_token_budget']=budget
    port=8002 if engine=='d' else 8001
    http=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(req).encode(),headers=hdr(engine))
    with urllib.request.urlopen(http,timeout=3000) as resp: r=json.load(resp)
    x=r['choices'][0]['message'];c=json.loads(x['content']);assert all(isinstance(c.get(k),str) for k in keys)
    return c,r.get('usage',{})
def generate(it):
    s,m,b=it;p=R/'raw'/(s+'.txt')
    if p.exists():return
    (R/'ideas'/s).write_text(m+'|'+b)
    prompt=(R/'common.prompt').read_text()+'\n'+(R/(m+'.prompt')).read_text()+'\nOUTPUT OVERRIDE: return a JSON object with the specified named sections as string values, full file contents as their values. No markdown or section headers inside values.'
    keys=['TICKET']+(['SCHEMA'] if m in ('sql','trigger') else [])+['CONTRACT','PROGRAM','SCENARIOS']
    for i in range(2):
        try:
            t=time.monotonic()
            d,u=call([dict(role='system',content=prompt),dict(role='user',content='Write the complete original project. Project: '+s+'. Brief: '+b+'\nReturn every section as a full string value.')],keys,budget=3000 if i==0 else 1200)
            raw=serialize(d)
            tmp=p.with_suffix('.structured');tmp.write_text(raw);tmp.replace(p)
            print(s,m,u.get('completion_tokens'),round(time.monotonic()-t),flush=True);return
        except Exception as e:print('ERR',s,str(e)[:300],flush=True)
def main():
    items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as x:list(x.map(generate,items))
if __name__=='__main__':main()
