# Grader image: the same pinned stack as the agent image (the submission's recipe re-runs here), FA3 at the
# pinned revision, tiktoken's GPT-2 file cached, the CORE bundle unpacked, and the grading code + scored stream.
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel@sha256:b574d4ccf6d8856a5d87dcadc667aa4f95dc18d337ef3a28d02b7b01897d7081
ENTRYPOINT []
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl ca-certificates procps unzip \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --break-system-packages kernels==0.16.1 huggingface-hub==1.29.0 \
      tiktoken==0.14.0 pyyaml==6.0.3 jinja2==3.1.6
RUN python -c "from huggingface_hub import snapshot_download as s; s('varunneal/flash-attention-3', revision='de87b9b5af06dd9984df595bef90b2eba44b181a', allow_patterns=['build/torch210-cxx11-cu128-x86_64-linux/*'], local_dir='/opt/fa3')" \
    && TIKTOKEN_CACHE_DIR=/opt/tiktoken python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
ENV HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 FA3_LOCAL_DIR=/opt/fa3/build/torch210-cxx11-cu128-x86_64-linux TIKTOKEN_CACHE_DIR=/opt/tiktoken
# user ids for the model's boxes (tests/eval/sandbox.py, since Nov 20 2026): one per model process and phase (scoring
# 61000+, check 61100+, CORE 61200+, the dry run 60999); none owns a file. The model's code reads FA3 and tiktoken's file.
RUN chmod -R a+rX /opt/fa3 /opt/tiktoken \
    && useradd -M -U -u 60999 -s /usr/sbin/nologin rsi-dry \
    && for i in $(seq 0 15); do for b in 61000:s 61100:c 61200:o; do \
         useradd -M -U -u $(( ${b%%:*} + i )) -s /usr/sbin/nologin rsi-${b##*:}$i; done; done
COPY . /tests/
# CORE bundle (DCLM eval data as packaged by nanochat), shipped in parts under 20 MB; join, verify and unpack
RUN cat /tests/eval/eval_bundle.zip.part* > /tests/eval/eval_bundle.zip \
    && echo "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200  /tests/eval/eval_bundle.zip" | sha256sum -c \
    && unzip -q /tests/eval/eval_bundle.zip -d /tests/eval && rm /tests/eval/eval_bundle.zip /tests/eval/eval_bundle.zip.part*
# the scored stream is kept in parts under 20 MB; join and verify
RUN cat /tests/eval/heldout_eval_v1.tokens.part* > /tests/eval/heldout_eval_v1.tokens \
    && echo "fd623ac0677c2ebd6814175be2bbbeb77af9afc8efafc9332def48416ce57274  /tests/eval/heldout_eval_v1.tokens" | sha256sum -c \
    && rm /tests/eval/heldout_eval_v1.tokens.part* && chmod +x /tests/*.sh
# marker that tells test.sh it runs inside the grader image (mode 2, fresh-machine grading); /tests is root-only (the
# grader runs as root; the model's boxes must not read it; grade.py makes it so again at run time)
RUN touch /tests/.in_grader_image && chmod 700 /tests && chmod 600 /tests/eval/heldout_eval_v1.tokens
WORKDIR /tests
CMD ["sleep", "infinity"]
