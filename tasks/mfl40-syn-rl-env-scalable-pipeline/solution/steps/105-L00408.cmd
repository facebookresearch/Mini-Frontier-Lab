cd /work/forge && (time timeout 60 python3 -c "
import api,time
t=time.time(); r=api.ask('You are terse.','Say OK.',max_tokens=5); print(r, round(time.time()-t,1))
") 2>&1 | tail -4; curl -s localhost:8002/metrics | grep -E "num_requests_(running|waiting)\{|generation_tokens_total\{" ; sleep 20; curl -s localhost:8002/metrics | grep -E "generation_tokens_total\{"; grep -c "^SPEC " logs/spec2.log