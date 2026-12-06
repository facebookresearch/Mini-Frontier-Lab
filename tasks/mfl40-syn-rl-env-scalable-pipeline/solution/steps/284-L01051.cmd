cat > /work/forge/reaudit2.py <<'EOF'
"""Second audit of every trimmed final instruction (ticket part of final3/<name>/instruction.md, i.e. after sentence
trimming and the last-line fix) against the normative code -> reaud/<name>.json.  python3 reaudit2.py <threads>"""
import sys, json, concurrent.futures as F
import finalize as Z
from common import R, wr
def one(n):
    out = R / 'reaud' / (n + '.json')
    if out.exists(): return
    try:
        tk = (R / 'final3' / n / 'instruction.md').read_text().rsplit('\n\n## Deliverable', 1)[0].strip()
        code = Z.body_of((R / 'cand' / n / 'environment/work/model.py').read_text())
        fs, deg, why = Z.audit(tk, code)
        wr(out, json.dumps({'name': n, 'false': fs, 'deleted': None, 'text': 'final'})); print('REAUD', n, len(fs), flush=True)
    except Exception as e:
        print('REAUDERR', n, repr(e)[:120], flush=True)
if __name__ == '__main__':
    names = [p.name for p in sorted((R / 'final3').iterdir())
             if (R / 'fincat' / (p.name + '.txt')).exists() and (R / 'fincat' / (p.name + '.txt')).read_text().strip() != 'clean' and not (R / 'reaud' / (p.name + '.json')).exists()]
    print('to re-audit', len(names), flush=True)
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(one, names))
    print('DONE', flush=True)
EOF
cd /work/forge && (nohup python3 reaudit2.py 160 > logs/reaud3.log 2>&1 &); sleep 3; head -2 logs/reaud3.log; date -u +%H:%M:%S