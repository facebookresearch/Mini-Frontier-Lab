cd /work/forge && (time timeout 100 python3 -c "
import api,time
t=time.time(); r=api.ask('You are terse.','Say OK.',max_tokens=5); print(r, round(time.time()-t,1))
") 2>&1 | tail -5; sed -n '/^def one/,/^def /p' finalize.py | head -60