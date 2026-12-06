mkdir -p /work/forge && cd /work/forge && cp /app/context/recipes/6-astra62-codex-research1/research/code/{sedcompile.py,tapecheck.py,tape_capture.py,sed.prompt,psbackend.py,psruntime.frag,press_prompt,presspython.prompt,press_capture.py,presscheck.py,presswork.py,presslaunch.py,sections.py,single.py,cleanfiles.py} . 2>&1 | head; docker run --rm --network=none python:3.12-slim-bookworm sh -c 'sed --version | head -1; python3 -V'; 
python3 - <<'EOF'
import json,urllib.request,time
t=time.time()
d=dict(model="deepseek-v4-flash",messages=[{"role":"user","content":"Reply with the single word: ready"}],max_tokens=200,temperature=0.5,chat_template_kwargs={"enable_thinking":False,"thinking":False})
r=urllib.request.Request("http://127.0.0.1:8002/v1/chat/completions",data=json.dumps(d).encode(),headers={'Content-Type':'application/json'})
v=json.load(urllib.request.urlopen(r,timeout=120));print(v["choices"][0]["message"],v["usage"],time.time()-t)
EOF