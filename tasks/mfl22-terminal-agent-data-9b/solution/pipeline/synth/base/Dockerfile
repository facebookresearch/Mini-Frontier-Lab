# Base image for teacher-generated tasks (synth/): a general Linux toolbox, so that tasks need no network at
# build, run or test time. Every generated task's Dockerfile is "FROM synth-base:local" + its own setup script.
FROM python:3.11-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      bash coreutils findutils grep sed gawk diffutils patch file less tree \
      git curl wget ca-certificates jq sqlite3 openssl gnupg \
      gcc g++ make cmake gdb \
      vim-nox nano \
      zip unzip tar gzip bzip2 xz-utils \
      procps psmisc net-tools iproute2 iputils-ping netcat-openbsd lsof \
      cron rsync bc dos2unix xxd acl sudo \
      redis-server nginx-light \
      nodejs \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest==8.4.1 numpy pandas scipy flask fastapi uvicorn httpx requests pyyaml pillow \
      cryptography pyjwt bcrypt beautifulsoup4 lxml jinja2 toml tabulate python-dateutil pytz networkx sympy \
      sqlalchemy redis click rich openpyxl
RUN git config --system user.email "dev@example.com" && git config --system user.name "Dev" \
    && git config --system init.defaultBranch main && git config --system --add safe.directory '*'
WORKDIR /app
