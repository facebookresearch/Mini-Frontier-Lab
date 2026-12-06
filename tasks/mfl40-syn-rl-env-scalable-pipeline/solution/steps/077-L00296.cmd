cd /work/forge && python3 - <<'EOF'
s=open('/work/forge/finalize.py').read()
old="""    io = sedlane.SEDIO if kind == 'sed' else __import__('pslane').PSIO
"""
new="""    if kind == 'sed': io = sedlane.SEDIO
    else:
        z = subprocess.run(['docker', 'run', '--rm', '--network=none', '-v', str(src / 'tests') + ':/t:ro', '-v', str(R / 'jobprofile.py') + ':/jobprofile.py:ro', '-w', '/t', '-e', 'PYTHONDONTWRITEBYTECODE=1', 'forge-press', 'python3', '/jobprofile.py'], capture_output=True, timeout=120)
        if z.returncode: shutil.rmtree(dst, ignore_errors=True); return False
        pj = json.loads(z.stdout); io = __import__('pslane').PSIO
        a = io.index('The procedure is checked on hidden jobs')
        io = io[:a] + 'The procedure is checked on %d hidden jobs. Every hidden job has exactly this structure (integer ranges and array lengths are the minimum and maximum that occur in the hidden jobs): `%s`. `/work/example.json` is one job of this kind and `/work/example-result.json` is the display list expected for it.' % (pj['n'], pj['profile'].replace('`', "'"))
"""
assert old in s; s=s.replace(old,new); open('/work/forge/finalize.py','w').write(s)
EOF
n=$(ls cand | grep '^ps-' | head -1); head -12 cand/$n/environment/work/model.py | cut -c1-200; python3 trajstat.py samp/s0/run; grep -c "^SPEC " logs/spec1.log; date