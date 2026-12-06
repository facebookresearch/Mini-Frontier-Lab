"""Run a consumer or build tool in the disposable checkout as an ordinary user."""
import os
from pathlib import Path
import subprocess

project = None
home = None

def prepare(path):
    for current, directories, files in os.walk(path):
        for item in [current] + [os.path.join(current, n) for n in directories + files]:
            try:
                if os.lstat(item).st_uid == 0:
                    os.chown(item, 65534, 65534, follow_symlinks=False)
            except FileNotFoundError:
                pass

def run(argv, *, cwd=None, input=b"", env=None, check=True, timeout=90):
    prepare(project)
    local_env = {**os.environ, "PATH": "/usr/local/go/bin:/usr/local/cargo/bin:" + os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8", "TZ": "UTC", "HOME": str(home),
                 "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
                 "GOFLAGS": "-buildvcs=false", "GOTOOLCHAIN": "local",
                 "GOPROXY": "off", "GOCACHE": str(home / "go-cache"),
                 "CARGO_NET_OFFLINE": "true", "CARGO_HOME": str(home / "cargo"),
                 "GIT_CONFIG_NOSYSTEM": "1"}
    if env:
        local_env.update({str(k): str(v) for k, v in env.items()})
    args = [str(arg) for arg in argv]
    completed = subprocess.run(args, cwd=cwd or project, env=local_env,
                               input=input.encode() if isinstance(input, str) else input,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                               user=65534, group=65534, extra_groups=())
    if check and completed.returncode:
        log = (completed.stdout[-1300:] + b"\n" + completed.stderr[-2200:]).decode(errors="replace")
        raise RuntimeError(f"{args[:8]!r} exited {completed.returncode}: {log}")
    return completed

# Some consumer tests launch a long-lived service or a native tool directly.
# Keep those subprocesses in the same ordinary-user context as run().
_BaseProcess = subprocess.Popen
class CheckoutProcess(_BaseProcess):
    def __init__(self, *args, **kwargs):
        if project is not None:
            if kwargs.get("user") is None:
                prepare(project)
            kwargs["user"] = 65534
            kwargs["group"] = 65534
            kwargs["extra_groups"] = ()
            if kwargs.get("cwd") is None:
                kwargs["cwd"] = project
            env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
            env.setdefault("OMP_NUM_THREADS", "1")
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["HOME"] = str(home)
            env["LC_ALL"] = "C.UTF-8"
            env["PATH"] = "/usr/local/go/bin:/usr/local/cargo/bin:" + env.get("PATH", "/usr/bin:/bin")
            env["GOTOOLCHAIN"] = "local"
            env["GOPROXY"] = "off"
            env["CARGO_NET_OFFLINE"] = "true"
            kwargs["env"] = env
        super().__init__(*args, **kwargs)

subprocess.Popen = CheckoutProcess
