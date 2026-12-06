cd /work/forge && cat > trajstat.py <<'EOF'
import json, sys, glob, os, time
def stat(d):
    r = {}
    p = os.path.join(d, 'result.json')
    if os.path.exists(p):
        try:
            j = json.load(open(p)); r = {'cat': j.get('category'), 'exit': j.get('agent_exit'), 'cap': j.get('format_error_at_token_cap'), 'sec': j.get('agent_seconds') or j.get('seconds')}
        except Exception as e: r = {'cat': 'badjson'}
    tp = os.path.join(d, 'trajectory.json'); n = 0; rc = 0; age = None
    if os.path.exists(tp):
        try:
            t = json.load(open(tp)); ms = t.get('messages', [])
            n = sum(1 for m in ms if m.get('role') == 'assistant')
            rc = sum(len(m.get('reasoning_content') or '') + len(m.get('content') or '') + len(json.dumps(m.get('tool_calls') or '')) for m in ms if m.get('role') == 'assistant')
            age = int(time.time() - os.path.getmtime(tp))
        except Exception: pass
    return n, rc, age, r
if __name__ == '__main__':
    for run in sys.argv[1:]:
        for d in sorted(glob.glob(run + '/*--seed-*')):
            n, rc, age, r = stat(d)
            print(os.path.basename(d)[:60].ljust(60), 'steps', n, 'chars', rc, 'idle', age, r)
EOF
python3 trajstat.py samp/s0/run; grep -c "^SED " logs/sed1.log; grep -c SEDERR logs/sed1.log; ls cand | wc -l