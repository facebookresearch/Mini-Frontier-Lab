"""Learn the decision to give a requested final line from actual failed and successful Muse completions."""
import re
from steering.capability import check
from steering.harness import user_reply
import expert

def words(n):
    single='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
    tens='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
    if n<20:return single[n]
    if n<100:return tens[n//10]+(' '+single[n%10] if n%10 else '')
    if n<1000:return single[n//100]+' hundred'+(' '+words(n%100) if n%100 else '')
    if n<1000000:return words(n//1000)+' thousand'+(' '+words(n%1000) if n%1000 else '')
    return str(n)
def line(co,val):
    text=user_reply(co)
    if not check(text,val):return
    found=[t.strip() for t in text.splitlines() if re.fullmatch(r'Answer:\s*'+re.escape(val),t.strip(),re.I) and t.strip().startswith('Answer:')]
    return found[-1] if found else None
def evidence(r):
    val=r['answer'].lower();reply=r['reply'].lower()
    plain=lambda s:re.sub(r'\s+',' ',re.sub(r'\band\b',' ',re.sub(r'(?<=\d),(?=\d)','',s.replace('-',' ')))).strip()
    def at(s,x):return bool(re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)',s))
    tail=plain(reply)[-270:]
    if at(tail,val) or (val.isdigit() and at(tail,words(int(val)))):return True
    # A tagless poem may spell out only the story. Require a conclusion, rather than an incidental number in the calculation.
    reason=plain(expert.body(r['completion']).lower())[-500:]
    pat=r'(?:answer|remainder|gives|thus|therefore|result|hence|total|so|=)\s*(?:is|:|=|,)?\s*'+re.escape(val)+r'(?!\w)'
    return bool(re.search(pat,reason))
def choices(actor,repairs):
    canon={}
    for r in actor+repairs:
        s=line(r.get('completion',r.get('pos','')),r['answer'])
        if s:canon.setdefault(r['prompt'],s)
    result=[]
    for r in actor:
        q=r['prompt'];co=r['completion'].rstrip();ans=r['answer'];reply=r['reply']
        if q not in canon or not reply or not co.endswith(expert.END) or check(reply,ans) or not evidence(r):continue
        start=co.rfind(expert.SWITCH)
        if start>=0:start+=len(expert.SWITCH)
        elif co.startswith(' to=user<|message|>'):start=len(' to=user<|message|>')
        else:continue
        body=co[start:-len(expert.END)].rstrip()
        # If the model wrote a decorated answer with the correct value, replace just that line.
        lines=list(re.finditer(r'(?im)^[^\w\n]*answer[^\w\n]{1,12}([^\n]*)',body))
        if lines:
            if not re.match(re.escape(ans)+r'(?!\w)',lines[-1][1].lstrip(' *#$:'),re.I):continue
            alt=co[:start]+body[:lines[-1].start()]+canon[q]+expert.END;kind='clean_line'
        elif 'Answer:' not in body:
            alt=co[:start]+body+'\n\n'+canon[q]+expert.END;kind='append_line'
        else:continue
        if check(user_reply(alt),ans):
            result.append(dict(prompt=q,pos=alt,neg=co,kind=kind))
    return result
def encoded(tok,pre,positive,negative):
    import torch
    p=tok.encode(positive,add_special_tokens=False);n=tok.encode(negative,add_special_tokens=False)
    k=next((i for i,(a,b) in enumerate(zip(p,n)) if a!=b),None)
    if k is None or len(pre)+k>2400:return
    ctx=pre+p[:k]
    def side(x):
        s=x[k:k+12];w=torch.ones(len(s));w[0]=max(1,len(s)-1);w/=w.sum()
        return dict(ids=ctx+s,np=len(ctx),pos=torch.arange(len(s),dtype=torch.int32),w=w,wa=w.clone())
    return side(p),side(n)
