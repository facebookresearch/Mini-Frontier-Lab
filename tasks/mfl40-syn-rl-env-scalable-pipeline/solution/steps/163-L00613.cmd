cd /work/forge && python3 - <<'EOF'
p='/work/forge/deliver.py'; s=open(p).read()
a=s.index('def publish(names, src=None):'); b=s.index("if __name__ == '__main__':")
new='''def publish(names, src=None, srcs=None):
    """names in priority order; srcs maps a name to its source folder (default src/<name>)."""
    src = src or (R / 'final'); led = ledger(); ok = []; where = {}
    for n in names:
        t = Path(srcs[n]) if srcs and n in srcs else src / n
        if not (t / 'instruction.md').exists(): continue
        rec = led.get((n, thash(t)))
        if rec and rec['admitted']: ok.append(n); where[n] = t
    ok = ok[:400]
    OUT.mkdir(parents=True, exist_ok=True); keep = set(ok)
    for p in list(OUT.iterdir()):
        if p.name not in keep or thash(p) != thash(where[p.name]):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    for n in ok:
        if not (OUT / n).exists(): shutil.copytree(where[n], OUT / n)
    return ok
'''
s=s[:a]+new+s[b:]
open(p,'w').write(s)
p='/work/forge/assemble.py'; s=open(p).read()
a=s.index("    if 'publish' in sys.argv:")
s=s[:a]+'''    fill = []
    nfill = int(os.environ.get('FILL', '0'))
    if nfill and len(chosen) < nfill:
        led = admit.ledger(); have = set(chosen)
        cands = [n for n in sorted((p.name for p in (R / 'cand').iterdir()), key=lambda n: (-killed(n), n))
                 if n not in have and eff_ok(n) and not n.startswith('ps-') and led.get((n, admit.thash(R / 'cand' / n)), {}).get('admitted')]
        fill = cands[:nfill - len(chosen)]
    print('fillers (draft tickets)', len(fill), flush=True)
    wr(R / 'adm' / 'fillers.txt', '\\n'.join(fill) + '\\n')
    if 'publish' in sys.argv:
        ok = deliver.publish(chosen + fill, R / 'final', {n: R / 'cand' / n for n in fill}); print('published', len(ok), round(time.time() - t0), flush=True)
'''
open(p,'w').write(s)
EOF
python3 -c "
import ast
for f in ('deliver','assemble'): ast.parse(open('/work/forge/%s.py'%f).read())
print('ok')"; date; for f in specP1 specP2 specS2 specS3; do echo "$f SPEC=$(grep -c '^SPEC ' logs/$f.log) ERR=$(grep -c SPECERR logs/$f.log)"; done; grep -h "^SPEC " logs/specS2.log logs/specS3.log | awk '{h=$3; for(i=4;i<=NF;i++) h=h" "$i; c[h]++} END{for(x in c) print c[x], x}' | sort -rn | head