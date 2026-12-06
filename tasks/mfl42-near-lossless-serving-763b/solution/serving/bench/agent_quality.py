"""Seeded multi-turn release investigation. Tool data and answers come from programs."""
import asyncio,aiohttp,random,json,string,sys,re
from pathlib import Path
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
def tool(name,descr,args):
    return {'type':'function','function':{'name':name,'description':descr,'parameters':{'type':'object','properties':{k:{'type':'string'} for k in args},'required':list(args),'additionalProperties':False}}}
TOOLS=[tool('resolve_job','Look up the current CI run and diagnostic script path for a project and branch.',('project','branch')),tool('read_job_file','Return the text of a file stored in a CI run.',('run_id','path'))]
def case(i):
    r=random.Random(1238107+i)
    rand=lambda k:''.join(r.choices(string.ascii_lowercase+string.digits,k=k))
    proj='wk-'+rand(5);branch='fix/'+rand(6); run='r'+rand(10);path='jobs/'+rand(5)+'/check.py'
    a=[r.randint(-7,28) for _ in range(5+i%4)];x=r.randint(1,9);y=r.randint(2,7);salt=r.randint(3,17)
    if i%3==0:
        ns=sorted(((j*x+k)%17,k) for j,k in enumerate(a))
        ans='-'.join(str((t+w+salt)%23) for t,w in ns[:3])
        code=f'a={a}\npairs=sorted(((i*{x}+v)%17,v) for i,v in enumerate(a))\nprint("-".join(str((u+v+{salt})%23) for u,v in pairs[:3]))'
    elif i%3==1:
        arr=a[:]
        for _ in range(y):arr=arr[1:]+[arr[0]+x]
        ans=f'{sum(arr[::2])}:{max(arr)-min(arr)}'
        code=f'a={a}\nfor _ in range({y}):\n    a=a[1:]+[a[0]+{x}]\nprint(f"{{sum(a[::2])}}:{{max(a)-min(a)}}")'
    else:
        state=salt
        for j in a:state=(state*x+j)%31
        ans=f'CI-{state:02d}'
        code=f'v={salt}\nfor k in {a}:\n    v=(v*{x}+k)%31\nprint(f"CI-{{v:02d}}")'
    return proj,branch,run,path,code,ans

async def benchmark():
    dst=Path(sys.argv[1]);dst.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as cli:
        async def one(i):
            project,branch,run,path,code,ans=case(i)
            msgs=[{'role':'system','content':'Investigate CI jobs using the supplied tools. When asked for program output, return the exact printed text.'},{'role':'user','content':f'For project {project} on branch {branch}, find its current job and read the diagnostic script identified by the job. Simulate the script and report exactly what it prints.'}]
            steps=[];u=0;err=None
            async def chat():
                nonlocal u
                b={'model':M,'messages':msgs,'tools':TOOLS,'tool_choice':'auto','max_tokens':1400,'temperature':.7,'top_p':.97,'seed':4718+i,'chat_template_kwargs':{'thinking':True},'reasoning_effort':'high' if i%2 else 'low'}
                async with cli.post('http://127.0.0.1:8000/v1/chat/completions',json=b) as resp:
                    v=await resp.json();assert resp.status==200,(resp.status,str(v)[:200])
                u+=v['usage']['completion_tokens']
                m=v['choices'][0]['message'];msgs.append({k:m[k] for k in ('role','content','reasoning','tool_calls') if m.get(k) is not None})
                return m
            try:
                for name,args,payload in [('resolve_job',{'project':project,'branch':branch},{'run_id':run,'diagnostic_script_path':path}),('read_job_file',{'run_id':run,'path':path},{'file_contents':code})]:
                    m=await chat()
                    t=m.get('tool_calls') or []
                    if len(t)!=1:raise ValueError('number of tool calls: '+str(len(t)))
                    f=t[0]['function']
                    if f['name']!=name or json.loads(f['arguments'])!=args:raise ValueError('unexpected '+f['name']+' '+f['arguments'])
                    steps.append(name)
                    msgs.append({'role':'tool','tool_call_id':t[0]['id'],'content':json.dumps(payload)})
                m=await chat()
                val=(m.get('content') or '').strip().strip('`').strip()
                # Score the final standalone answer, with or without a markdown
                # fence. The parser does not see the expected string; intermediate
                # arithmetic in a reasoning trace cannot count as the answer.
                patterns=(r'(?<![0-9])[0-9]+-[0-9]+-[0-9]+(?![0-9])',
                          r'(?<![0-9])-?[0-9]+:[0-9]+(?![0-9])',r'CI-[0-9]{2}(?![0-9])')
                extracted=re.findall(patterns[i%3],val)
                ok=bool(extracted) and extracted[-1]==ans
            except Exception as exc:
                err=str(exc);ok=False;val=None
            return dict(case=i,steps=steps,answer=val,expected=ans,tokens=u,ok=ok,error=err)
        vs=await asyncio.gather(*[one(i) for i in range(36)])
    (dst/'agent-quality.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in vs))
    print('Tool chains',sum(len(v['steps'])==2 for v in vs),'/',len(vs),'Exact program output',sum(v['ok'] for v in vs),'/',len(vs),'request/tool errors',sum(v['error'] is not None for v in vs),'total generated tokens',sum(v['tokens'] for v in vs))
asyncio.run(benchmark())
