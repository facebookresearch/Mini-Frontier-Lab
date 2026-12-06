# The training loop's evaluation image (tracking evaluations and the final evaluation): the pinned vLLM 0.23 image that
# #30 uses (PyTorch 2.11, Transformers 5.12), plus PyArrow and the IFEval checkers' packages (as #3's grader pins them),
# and for the terminal part the pieces of #22's grader image (terminal-agent-sft-data-9b/tests/Dockerfile): Docker 28.3.3
# (CLI and daemon) for the task containers, and the rollout harness's Python 3.12.12 venv (its shared runner lock and
# mini-swe-agent 2.4.6 at the same commit).
FROM vllm/vllm-openai:v0.23.0@sha256:6d8429e38e3747723ca07ee1b17972e09bb9c51c4032b266f24fb1cc3b22ed8f
ENTRYPOINT []
USER root
# apt through the kernel.org mirror with short timeouts, without the deadsnakes PPA (as tools/build_stage.py's stage
# images: on Nov 11 Daytona's builders failed to resolve archive.ubuntu.com for hours)
RUN printf 'Acquire::Retries "3";\nAcquire::http::Timeout "20";\nAcquire::https::Timeout "20";\n' > /etc/apt/apt.conf.d/80-loop-net; \
    rm -f /etc/apt/sources.list.d/*deadsnakes*; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
      [ -f "$f" ] && sed -i -e 's#http://archive.ubuntu.com/ubuntu#http://mirrors.edge.kernel.org/ubuntu#g' -e 's#http://security.ubuntu.com/ubuntu#http://mirrors.edge.kernel.org/ubuntu#g' "$f"; done; \
    t0=$(date +%s); apt-get update > /tmp/apt-probe.log 2>&1; rc=$?; \
    grep -E "^(Err|Ign|W:|E:)" /tmp/apt-probe.log || true; \
    echo "loop apt probe: apt-get update exit $rc in $(( $(date +%s) - t0 )) s"; \
    rm -rf /var/lib/apt/lists/* /tmp/apt-probe.log; true
RUN python3 -m pip install --no-cache-dir pyarrow==21.0.0 langdetect==1.0.9 nltk==3.9.3 immutabledict==4.2.2 emoji==2.14.1 \
      syllapy==0.8.0 absl-py==2.5.0 \
 && for i in 1 2 3; do python3 -c "import nltk, sys; sys.exit(0 if all(nltk.download(x, download_dir='/usr/share/nltk_data', raise_on_error=True) for x in ('punkt', 'punkt_tab')) else 1)" && break; sleep 10; done
# Docker's apt packages for this image's Ubuntu release, else Docker's static binaries; apt is tried up to five times
# (the builder's DNS has dropped out for minutes).
RUN for i in 1 2 3 4 5; do (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl ca-certificates gnupg procps git iptables) && break; sleep 30; done && command -v git && command -v iptables \
    && { ( . /etc/os-release \
           && install -m 0755 -d /etc/apt/keyrings \
           && curl -fsSL --retry 5 https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
           && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
             > /etc/apt/sources.list.d/docker.list \
           && apt-get update \
           && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
             "docker-ce=5:28.3.3-1~ubuntu.${VERSION_ID}~${VERSION_CODENAME}" \
             "docker-ce-cli=5:28.3.3-1~ubuntu.${VERSION_ID}~${VERSION_CODENAME}" containerd.io=1.7.23-1 \
             "docker-buildx-plugin=0.27.0-1~ubuntu.${VERSION_ID}~${VERSION_CODENAME}" ) \
         || ( rm -f /etc/apt/sources.list.d/docker.list \
              && curl -fsSL --retry 5 https://download.docker.com/linux/static/stable/x86_64/docker-28.3.3.tgz -o /tmp/docker.tgz \
              && tar -xzf /tmp/docker.tgz -C /tmp && install -m 0755 /tmp/docker/* /usr/local/bin/ \
              && rm -rf /tmp/docker /tmp/docker.tgz ); } \
    && docker --version && dockerd --version \
    && rm -rf /var/lib/apt/lists/*
COPY loop/eval/terminal/harness/shared_harness/requirements.lock /opt/loop-build/harness.lock
ENV UV_PYTHON_INSTALL_DIR=/opt/uvpython \
    UV_PYTHON_INSTALL_MIRROR=https://github.com/astral-sh/python-build-standalone/releases/download
# as #22's grader image: uv in its own target directory, no bytecode compile, a raised open-files limit
RUN export UV_COMPILE_BYTECODE=0; ulimit -n 65536 2> /dev/null || ulimit -n "$(ulimit -Hn)" || true; \
    python3 -m pip install --no-cache-dir --target /opt/uvbin uv==0.13.6 \
    && /opt/uvbin/bin/uv python install 3.12.12 \
    && /opt/uvbin/bin/uv venv --python 3.12.12 /opt/harness-venv \
    && /opt/uvbin/bin/uv pip install --python /opt/harness-venv/bin/python --no-deps -r /opt/loop-build/harness.lock \
    && /opt/uvbin/bin/uv pip install --python /opt/harness-venv/bin/python --no-deps \
      'mini-swe-agent @ git+https://github.com/SWE-agent/mini-swe-agent.git@04d809ceab9df28f9adaed044884180159172930' \
    && /opt/harness-venv/bin/python -c "import minisweagent, litellm, yaml"
ENV NLTK_DATA=/usr/share/nltk_data HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
COPY loop/ /opt/loop/
RUN chmod 755 /opt/loop/*.sh /opt/loop/*.py && mkdir -p /app/eval /app/loop/in
WORKDIR /app
CMD ["sleep", "infinity"]
