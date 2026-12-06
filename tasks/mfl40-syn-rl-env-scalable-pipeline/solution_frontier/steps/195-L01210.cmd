mkdir -p build-archive archive
cat > build-archive/Dockerfile <<'EOF'
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir cython==3.3.0
EOF
DOCKER_BUILDKIT=0 docker build --network host --add-host aptcache:127.0.0.1 --add-host pypi:127.0.0.1 -t lab-archive-compiler build-archive > logs/build-archive 2>&1