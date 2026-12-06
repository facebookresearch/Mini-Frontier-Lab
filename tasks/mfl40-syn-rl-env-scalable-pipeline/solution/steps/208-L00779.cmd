cat > /tmp/iopatch.py <<'EOF'
import pathlib
R = pathlib.Path('/work/forge')
def rep(path, a, b):
    p = R / path; s = p.read_text(); assert s.count(a) == 1, (path, a, s.count(a)); p.write_text(s.replace(a, b)); print('patched', path)
rep('sedlane.py', "The script may use at most 10 CPU seconds per document.",
    "Each run of the script is limited to 10 CPU seconds, 30 seconds of wall-clock time and 3 MiB of output; the reference solution stays inside these limits on every hidden document.")
rep('pslane.py', "No other files, resources or helper processes are available, and each job may use at most 13 CPU seconds.",
    "No other files, resources or helper processes are available. Each job is limited to 13 CPU seconds and 26 seconds of wall-clock time, and neither loading the file nor calling the procedure may write anything to standard output or standard error.")
rep('finalize.py', "    if kind == 'sed': io = sedlane.SEDIO\n",
    "    if kind == 'sed':\n        io = sedlane.SEDIO; df = dst / 'environment/Dockerfile'; d = df.read_text()\n        if 'GNU sed' not in d: wr(df, d.replace('WORKDIR /work', \"RUN sed --version | head -n 1 | grep -qx 'sed (GNU sed) 4.9'\\nWORKDIR /work\", 1))\n")
rep('assemble.py', "    todo = [n for n in names if not (R / 'final' / n / 'instruction.md').exists()]\n    with F.ThreadPoolExecutor(workers) as ex: list(ex.map(safe, todo))\n    return [n for n in names if (R / 'final' / n / 'instruction.md').exists()]\n",
    "    def cur(n):\n        p = R / 'final' / n / 'instruction.md'; return p.exists() and 'wall-clock time' in p.read_text()\n    todo = [n for n in names if not cur(n)]\n    with F.ThreadPoolExecutor(workers) as ex: list(ex.map(safe, todo))\n    return [n for n in names if cur(n)]\n")
EOF
cd /work/forge && grep -n "SEDIO\b" sedlane.py | head -3 | cut -c1-120; grep -n "^PSIO\|PSIO =" pslane.py | head -3 | cut -c1-120; grep -c "wall-clock" sedlane.py pslane.py; tail -3 logs/asm2.log | cut -c1-200; date -u +%H:%M:%S; cat logs/wj1t.log | cut -c1-160