"""Use free batch capacity for independent short author/auditor calls; no setting of the official rollout changes."""
import json,urllib.request,time,random,threading
def capacity():
 m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
 def per(k,r):return float(next(l for l in m.splitlines() if l.startswith('vllm:'+k+'{engine="'+str(r)+'"')).rsplit(' ',1)[1])
 a=[]
 for r in (0,1):a.append((per('kv_cache_usage_perc',r)+.035*per('num_requests_waiting',r),r))
 return min(a)
def request(messages,max_tokens=2400,temperature=.18,json_mode=False,threshold=.77):
 for _ in range(100):
  try:
   load,r=capacity()
   if load<threshold:break
  except Exception:pass
  time.sleep(4.5)
 else:raise RuntimeError('replica occupied')
 j=dict(model='qwen38-27b',messages=messages,temperature=temperature,top_p=.95,max_tokens=max_tokens,chat_template_kwargs={'enable_thinking':False})
 if json_mode:j['response_format']={'type':'json_object'}
 data=json.dumps(j).encode();q=urllib.request.Request('http://127.0.0.1:8001/v1/chat/completions',data=data,headers={'Content-Type':'application/json','X-data-parallel-rank':str(r)})
 with urllib.request.urlopen(q,timeout=1500) as f:v=json.load(f)
 c=v['choices'][0];return c['message'].get('content',''),c.get('finish_reason'),v.get('usage',{}),''
