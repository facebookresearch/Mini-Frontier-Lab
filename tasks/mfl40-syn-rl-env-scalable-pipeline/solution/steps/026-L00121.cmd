cd /work/forge && cat > common.py <<'EOF'
import os, json, shutil, subprocess, tempfile, hashlib, traceback, sys, time, re
from pathlib import Path
R = Path('/work/forge')
BASE = 'python:3.12-slim-bookworm'
TOML = '''version = "1.0"

[metadata]
category = "software-engineering"
difficulty = "hard"

[agent]
timeout_sec = 14400

[verifier]
timeout_sec = 900

[environment]
build_timeout_sec = 900
cpus = 2
memory_mb = 4096
storage_mb = 4096
gpus = 0
'''
TEST = '''#!/bin/sh
mkdir -p /logs/verifier
cd /tests
if PYTHONDONTWRITEBYTECODE=1 python3 /tests/verify.py > /logs/verifier/verify.log 2>&1; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
'''
def wr(p, s, m=None):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(s)
    if m is not None: p.chmod(m)
def h(s): return hashlib.sha256(s.encode()).hexdigest()[:16]
def js(p, d): wr(p, json.dumps(d))
def docker_run(src_dir, cmd, image=BASE, timeout=120, mem='1g'):
    return subprocess.run(['docker', 'run', '--rm', '--network=none', '--cpus=1', '--memory=' + mem, '--pids-limit=64',
                           '-e', 'PYTHONDONTWRITEBYTECODE=1', '-v', str(src_dir) + ':/src:ro', image] + cmd,
                          capture_output=True, timeout=timeout)
EOF
cat > sedcheck_native.py <<'EOF'
import os, subprocess, tempfile, resource
def native(path, text):
    env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'LANG': 'C'}
    def limit():
        resource.setrlimit(resource.RLIMIT_CPU, (10, 11)); resource.setrlimit(resource.RLIMIT_FSIZE, (3 * 1024 * 1024, 3 * 1024 * 1024))
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        z = subprocess.run(['/usr/bin/sed', '--sandbox', '-E', '-n', '-f', path], input=text.encode('ascii'), stdout=out, stderr=err, cwd='/tmp', env=env, preexec_fn=limit, timeout=30)
        if z.returncode:
            err.seek(0); raise ValueError('sed exited ' + str(z.returncode) + ' ' + err.read(450).decode('utf8', 'replace'))
        out.seek(0); return out.read().decode('ascii', 'replace')
EOF
cp sedcheck_native.py tapecheck.py; echo ok