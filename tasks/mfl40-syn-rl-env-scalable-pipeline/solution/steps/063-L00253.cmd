cd /work/forge && rm -rf /app/output/.staging /app/output/.old && python3 - <<'EOF'
s=open('/work/forge/deliver.py').read()
i=s.index("    tmp = Path('/app/output/.staging')"); j=s.index("    return ok")
new='''    OUT.mkdir(parents=True, exist_ok=True); keep = set(ok)
    for p in list(OUT.iterdir()):
        if p.name not in keep or thash(p) != thash(src / p.name):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    for n in ok:
        if not (OUT / n).exists(): shutil.copytree(src / n, OUT / n)
'''
open('/work/forge/deliver.py','w').write(s[:i]+new+s[j:])
EOF
python3 deliver.py adm/first.txt /work/forge/cand && python3 /opt/rsi/check_submission.py 2>&1 | tail -3 | cut -c1-300; ls /app/output/tasks | wc -l; mount | grep -c "/app/output"