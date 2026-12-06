"""Summarize actual shipped inputs without interpreting the ticket or guessing their types."""
import os,sys,json,collections,math,itertools,traceback
from pathlib import Path
sys.path.insert(0,'/project/tests')
import model,fixtures
M=os.environ['METHOD'];facts={};nodes=0
def log(path,t,v=None):
    global nodes;nodes+=1
    if path not in facts and len(facts)>320:return
    old=facts.setdefault(path,{}).setdefault(t,[0,None,None]);old[0]+=1
    if v is not None:old[1]=v if old[1] is None else min(old[1],v);old[2]=v if old[2] is None else max(old[2],v)
def walk(d,path,level=0):
    if level>6 or nodes>140000:return
    t=type(d).__name__
    if isinstance(d,(dict,list,str)):v=len(d)
    elif type(d) in (int,float):v=d
    else:v=None
    log(path,t,v)
    if isinstance(d,dict):
        for k,v in list(d.items())[:36]:walk(v,path+'.'+str(k)[:38],level+1)
    if isinstance(d,(list,tuple)):
        for v in list(d[:100])+list(d[-4:] if len(d)>100 else []):walk(v,path+'[]',level+1)
n=0;top=collections.Counter();xmltags=collections.Counter();jsonstrings=0;examples=[]
for big in ([False,True] if M in ('perf','indexlog','windowabi') else [False]):
    docs=fixtures.cases(714392,large=True) if big else fixtures.cases(714392)
    for i,d in enumerate(docs):
        if i>75:break
        if M=='inverse':
            c,y=d;d={'context':c,'observation':model.encode(c,y)}
        if M=='sql':
            from checklib import normdb
            d=normdb(Path('/project/tests/schema.sql').read_text(),d)
        n+=1;top[type(d).__name__]+=1;walk(d,'input')
        if isinstance(d,str):
            if M in ('xslt','flowxml'):
                import xml.etree.ElementTree as E
                root=E.fromstring(d);xmltags[root.tag]+=1
                for e in root.iter():
                    log('elements/'+str(e.tag),'children',len(e))
                    for k,v in e.attrib.items():
                        if str(v).lstrip('-').isdigit() and len(v)<15:log('elements/'+str(e.tag)+'/attrs/'+k,'numeric attribute',int(v))
            else:
                try:v=json.loads(d);jsonstrings+=1;walk(v,'decoded string')
                except Exception:pass
        if len(examples)<2:examples.append(str(d)[:320])
select=sorted(facts,key=lambda p:(p.count('[]')+p.count('.')+p.count('/'),p))[:100]
print(json.dumps(dict(documents=n,top=dict(top),json_strings=jsonstrings,xml_roots=dict(xmltags),profile={k:facts[k] for k in select},examples=examples),ensure_ascii=True))
