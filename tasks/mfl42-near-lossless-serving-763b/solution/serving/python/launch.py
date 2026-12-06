"""Supervise vLLM and its one-time warm-up under the caller's UID."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

port, host, model = sys.argv[1:4]
pending = Path(os.environ["DSV41_WARMUP_FLAG"])
pending.touch()
children = []
stopping = None
stop_by = None

def sign_group(child, sig):
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass

def shutdown(sig, _):
    global stopping, stop_by
    if stopping is None:
        stopping, stop_by = sig, time.monotonic() + 30.
    for child in tuple(children):
        sign_group(child, sig)

signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)
status = 1
try:
    server = subprocess.Popen(sys.argv[4:], start_new_session=True)
    children.append(server)
    with (pending.parent / f"warmup-{port}.log").open("w") as log:
        warmer = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("warmup.py")),
             "--port", port, "--host", host, "--model", model, "--flag", str(pending)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(warmer)
        if stopping is not None:
            shutdown(stopping, None)
        while server.poll() is None:
            if stopping is None and warmer.poll() is not None and pending.exists():
                # Warm-up must demonstrate successful generation before publishing readiness.
                shutdown(signal.SIGTERM, None)
            if stop_by is not None and time.monotonic() >= stop_by:
                for child in children:
                    sign_group(child, signal.SIGKILL)
                break
            time.sleep(.25)
        status = server.wait()
finally:
    # Workers may outlive a failed engine leader. Both child groups were
    # created by this process with start_new_session=True; close the groups
    # even when poll() has already reaped their original leaders.
    for child in reversed(children):
        sign_group(child, signal.SIGTERM)
    deadline = time.monotonic() + 8.
    while time.monotonic() < deadline:
        for child in children:
            child.poll()
        live_group = False
        for child in children:
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                continue
            else:
                live_group = True
        if not live_group:
            break
        time.sleep(.15)
    for child in reversed(children):
        sign_group(child, signal.SIGKILL)
        child.wait()
    pending.unlink(missing_ok=True)
sys.exit(status if status >= 0 else 128-status)
