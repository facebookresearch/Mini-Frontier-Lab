cd /work/forge && pkill -f "repair.py 40 [3]" ; cat > trim.py <<'EOF'
"""Programmatic repair of an audited ticket: delete every sentence the auditor quoted as false (no rewriting, so no new
claims can appear). trimmed(ticket, quotes) -> (text, n_deleted) or None when a quote cannot be located."""
import re
def _norm(t): return re.sub(r'\s+', ' ', re.sub(r'[*`_]', '', t)).strip().lower()
def _sents(line): return re.split(r'(?<=[.!?])\s+(?=[A-Z`*(\[])', line)
def trimmed(ticket, quotes):
    lines = ticket.split('\n'); n = 0
    for q in quotes:
        nq = _norm(q).rstrip('.')
        if len(nq) < 12: return None
        qt = set(re.findall(r'[a-z0-9_]+', nq)); best = None
        for i, line in enumerate(lines):
            if not line.strip() or line.lstrip().startswith('#'): continue
            m = re.match(r'^(\s*(?:[-*]|\d+\.)\s+)?(.*)$', line); pre, body = m.group(1) or '', m.group(2)
            ss = _sents(body)
            for j, s in enumerate(ss):
                ns = _norm(s).rstrip('.')
                if not ns: continue
                st = set(re.findall(r'[a-z0-9_]+', ns))
                if nq in ns or ns in nq: score = 2.0 + len(ns)
                else:
                    score = len(qt & st) / max(1, len(qt | st))
                    if score < 0.72: continue
                if best is None or score > best[0]: best = (score, i, j, pre, ss)
        if best is None: return None
        # a quote can span several sentences of one line: drop every sentence of that line contained in the quote
        _, i, j, pre, ss = best
        keep = [s for k, s in enumerate(ss) if not (k == j or (_norm(s).rstrip('.') and _norm(s).rstrip('.') in nq))]
        lines[i] = (pre + ' '.join(keep)) if keep else '\x00'; n += 1
    out = [l for l in lines if l != '\x00']
    # drop headings left without content
    res = []
    for k, l in enumerate(out):
        if l.lstrip().startswith('#') and k > 0:
            rest = [x for x in out[k + 1:] if x.strip()]
            if not rest or rest[0].lstrip().startswith('#'): continue
        res.append(l)
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(res)).strip()
    return text, n
if __name__ == '__main__':
    import sys, json
    from common import R
    for p in sorted((R / 'spec').glob('*.json')):
        j = json.loads(p.read_text())
        if not j['false']: continue
        tk = (R / 'ticket' / (j['name'] + '.md')).read_text()
        r = trimmed(tk, [f['quote'] for f in j['false']])
        print(j['name'], len(j['false']), 'ok words %d -> %d' % (len(tk.split()), len(r[0].split())) if r else 'NOT LOCATED')
EOF
python3 trim.py | head -40; python3 trim.py | awk '{print ($3=="NOT")?"notlocated":"ok"}' | sort | uniq -c