#!/usr/bin/env bash
# Adapted from a shared Docker bootstrap script (Oct 28); only change: Docker Hub pull-through mirror.
# CPU-only Daytona Docker host. Run inside an owned, fresh Ubuntu 22.04 sandbox.
set -euo pipefail
STEP0_LOG=${STEP0_LOG:-/var/log/synthetic-rl-step0}
# Sysbox provisions /var/lib/docker for nested Docker. An arbitrary overlay-backed
# directory can reject overlay2 mounts; record the selected driver instead of forcing it.
STEP0_ROOT=${STEP0_ROOT:-/var/lib/docker}
STEP0_RUN=${STEP0_RUN:-/run/synthetic-rl-step0}
export DOCKER_HOST="unix://$STEP0_RUN/docker.sock"
mkdir -p "$STEP0_LOG" "$STEP0_ROOT" "$STEP0_RUN"
test "$(id -u)" = 0
. /etc/os-release
test "$ID:$VERSION_ID" = ubuntu:22.04
install_start=$(date +%s.%N)
already_installed=false
if command -v dockerd >/dev/null; then
  already_installed=true
else
  export DEBIAN_FRONTEND=noninteractive
  {
    apt-get update
    apt-get install -y --no-install-recommends ca-certificates curl gnupg iptables python3
    install -m 0755 -d /etc/apt/keyrings
    curl --fail --silent --show-error --max-time 60 https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu jammy stable\n' "$(dpkg --print-architecture)" > /etc/apt/sources.list.d/docker.list
    apt-get update
    apt-get install -y --no-install-recommends docker-ce=5:28.3.3-1~ubuntu.22.04~jammy docker-ce-cli=5:28.3.3-1~ubuntu.22.04~jammy containerd.io=1.7.23-1 docker-buildx-plugin=0.27.0-1~ubuntu.22.04~jammy
  } > "$STEP0_LOG/install_docker.log" 2>&1
fi
install_end=$(date +%s.%N)
python3 - "$STEP0_LOG" "$install_start" "$install_end" "$already_installed" <<'PY'
import json, pathlib, sys
out, start, installed, existing = sys.argv[1:]
pathlib.Path(out, "install_timing.json").write_text(json.dumps({"seconds": float(installed)-float(start), "already_installed": existing == "true"}, indent=2)+"\n")
PY
if ! docker info > /dev/null 2>&1; then
  setsid dockerd --registry-mirror=https://mirror.gcr.io --host="$DOCKER_HOST" --data-root="$STEP0_ROOT" --exec-root="$STEP0_RUN/exec" --pidfile="$STEP0_RUN/docker.pid" --mtu 1460 > "$STEP0_LOG/dockerd.log" 2>&1 < /dev/null &
  daemon_pid=$!
  for ((attempt=0;attempt<60;attempt++)); do
    docker info > /dev/null 2>&1 && break
    kill -0 "$daemon_pid" 2>/dev/null || { tail -20 "$STEP0_LOG/dockerd.log"; exit 2; }
    sleep 1
  done
  docker info > /dev/null 2>&1
fi
ready=$(date +%s.%N)
docker version --format '{{json .}}' > "$STEP0_LOG/docker_version.json"
docker info --format '{{json .}}' > "$STEP0_LOG/docker_info.json"
python3 - "$STEP0_LOG" "$install_start" "$install_end" "$ready" "$already_installed" "$STEP0_ROOT" <<'PY'
import json, pathlib, sys
out, start, installed, ready, existing, data_root = sys.argv[1:]
info = json.loads(pathlib.Path(out, "docker_info.json").read_text())
result = {"docker_install_seconds": float(installed)-float(start), "dockerd_ready_seconds": float(ready)-float(installed), "bootstrap_seconds": float(ready)-float(start), "already_installed": existing == "true", "mtu": 1460, "docker_ce_version": "28.3.3", "socket": "/run/synthetic-rl-step0/docker.sock", "data_root": data_root, "storage_driver": info["Driver"]}
pathlib.Path(out, "bootstrap.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result), flush=True)
PY
