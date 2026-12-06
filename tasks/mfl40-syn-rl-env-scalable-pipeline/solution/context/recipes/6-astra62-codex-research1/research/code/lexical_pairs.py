"""Compare close project names on the actual operations, prioritizing pairs co-selected in the current delivery."""
from distinct import *
from confirmpair import C
import difflib
def tokens(s):
    words=re.findall(r'[a-z0-9]+',s)
    def stem(x):
        roots=['restructur','restruct','resolv','inherit','reconstruc','overrid','redirect','group','accumul','transform','aggregat','compil','generat','calcul','serializ','align','referenc','migrat','segment','mapping','resampl']
        return next((r[:7] for r in roots if x.startswith(r)),re.sub(r'(izing|ments|ation|ing|ed|es|s)$','',x))
    return [stem(x) for x in words if x not in ['to','with','of','for','from','by','under','and','a','the','using','report','xml','json']]
S=R/'lexpairs';S.mkdir(exist_ok=True)
def compare(row):
    sim,a,b=row;f=C/pairfile(a,b).name
    if f.exists():return
    def data(s):
        p=R/'admitted'/s;core=read(U/'keys'/(s+'.json'),{})
        return s+': '+core.get('core','')+'\n'+domain(p)[:2800]+'\nActual primitive operations and result:\n'+(p/'environment/work/model.py').read_text()[-8200:]
    pr="Compare ONLY these two terminal tasks. Ignore the names and shared harness. Identify the actual work, essential state/mechanism and computed result in each. Do they ask the same core problem with superficial changes or do they differ in a material computation? The same programming language, infrastructure, umbrella algorithm or high-level engineering genre does not decide this. A different vocabulary, file type, or small extra rule on an otherwise identical computed object does not make a distinct task. Write a specific reason first, then verdict DUPLICATE or DISTINCT."
    try:
        j,_=call([dict(role='system',content=pr),dict(role='user',content=data(a)+'\n\nSECOND PROJECT:\n'+data(b))],['reason','verdict'],limit=950,budget=0,temp=.12,engine='q');v=j['verdict'].strip().upper();assert v in ('DUPLICATE','DISTINCT')
        o=dict(a=a,b=b,dup=v=='DUPLICATE',sim=round(sim,4),format='two-only',prior=read(pairfile(a,b),{}).get('dup',False),why=j['reason'],route='close-slug evidence-first')
        js(S/f.name,o)
        if not f.exists():js(f,o)
        print('LEX',a,b,v,flush=True)
    except Exception as e:print('LEXERR',str(e)[:105],flush=True)
def main():
    rows=read(R/'selection/manifest.json')['rows'];names=[r['s'] for r in rows]
    opts=[]
    for i,a in enumerate(names):
        x=tokens(a);X=set(x)
        for b in names[i+1:]:
            y=tokens(b);Y=set(y);n=len(X&Y)
            if n<2 and not (min(len(X),len(Y))<=2 and n and (a[:8]==b[:8] or a in b or b in a)):continue
            j=n/len(X|Y);over=n/min(len(X),len(Y));sim=.41*j+.29*over+.30*difflib.SequenceMatcher(None,' '.join(x),' '.join(y)).ratio()
            if sim>.425 and not (C/pairfile(a,b).name).exists():opts.append((sim,a,b))
    opts.sort(reverse=True);opts=opts[:93]
    js(S/'design.json',dict(count=len(opts),candidates=opts))
    with F.ThreadPoolExecutor(7) as ex:list(ex.map(compare,opts))
if __name__=='__main__':main()
