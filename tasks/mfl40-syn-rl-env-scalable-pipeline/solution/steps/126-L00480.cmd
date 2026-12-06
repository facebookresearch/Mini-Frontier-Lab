cd /work/forge && python3 - <<'EOF'
p='/work/forge/finalize.py'; s=open(p).read()
old=s[s.index('def parse_json(txt):'):s.index('def audit(tk, code):')]
new='''def parse_json(txt):
    """Last decodable JSON object in the reply that has the key false_statements (replies may carry other braces)."""
    dec = json.JSONDecoder(); best = None; i = txt.find('{')
    while i != -1:
        try:
            obj, end = dec.raw_decode(txt[i:])
            if isinstance(obj, dict) and 'false_statements' in obj: best = obj; i = txt.find('{', i + end); continue
        except Exception: pass
        i = txt.find('{', i + 1)
    if best is None: raise ValueError('no audit object')
    return best
'''
s=s.replace(old,new)
s=s.replace("        if fs and not deg:\n","        wr(R / 'ticket' / (s + '.md'), tk + '\\n')\n        if fs:\n")
open(p,'w').write(s)
import importlib,sys
sys.path.insert(0,'/work/forge'); import finalize
print(finalize.parse_json('thinking {a} then {"false_statements": [{"quote": "x {y}", "why": "z"}], "degenerate": false, "degenerate_why": ""} trailing }'))
EOF
grep -n "if fs:" finalize.py; python3 - <<'EOF'
# list for instance 2: new eff-passers first, then spec2 reversed
new=open('/tmp/spec3.txt').read().split(); old=open('/tmp/spec2.txt').read().split()
open('/tmp/spec4.txt','w').write('\n'.join(new+old[::-1])+'\n'); print(len(new),len(old))
EOF
(nohup python3 finalize.py /tmp/spec4.txt 100 > logs/spec4.log 2>&1 &); sleep 1; sed -i 's/if not j\[.degenerate.\] and not j\[.false.\] and/if not j["false"] and/' assemble.py; grep -n 'not j\["false"\]' assemble.py; sed -n '/^def final_folder/,/^    src = /p' finalize.py