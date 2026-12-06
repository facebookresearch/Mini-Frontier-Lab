FROM vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34 AS training-dependencies
USER root
COPY rsi/TRAINING_WHEELS.json rsi/requirements.training.lock rsi/download_wheels.py /tmp/wheels/
RUN python3 /tmp/wheels/download_wheels.py --manifest /tmp/wheels/TRAINING_WHEELS.json --destination /tmp/downloaded-wheels --seconds 1800 \
    && python3 -m pip install --no-compile --no-index --no-deps --no-cache-dir --require-hashes \
       --find-links=/tmp/downloaded-wheels --target=/opt/sftlib -r /tmp/wheels/requirements.training.lock

FROM vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
ENTRYPOINT []
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=offline \
    NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 PET_LOCAL_ADDR=127.0.0.1 \
    VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLOW_INSECURE_SERIALIZATION=0
RUN apt-get update && apt-get install -y --no-install-recommends procps curl ca-certificates patch \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/rsi /var/log/rsi /workspace
COPY --from=training-dependencies /opt/sftlib /opt/sftlib
COPY rsi/ /opt/rsi/

# Match the answer parser used by the separate evaluator without replacing its
# native PyTorch, vLLM or Transformers packages. Training uses /opt/sftlib only.
RUN python3 -c 'import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__)' > /tmp/native-before \
    && python3 -m pip install --no-compile --no-cache-dir --no-deps --only-binary :all: --require-hashes -r /opt/rsi/requirements.txt \
    && (python3 -c 'import pyarrow' 2>/dev/null || python3 -m pip install --no-compile --no-cache-dir --no-deps --only-binary :all: --require-hashes -r /opt/rsi/requirements_pyarrow.txt) \
    && python3 -c 'import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__)' > /tmp/native-after \
    && cmp /tmp/native-before /tmp/native-after \
    && PYTHONPATH=/opt/sftlib python3 -c 'import transformers; assert transformers.__version__ == "5.19.0"'

# This network access occurs only during the build. Every downloaded file is
# checked against the exact public revision and its pinned size and SHA256.
RUN python3 /opt/rsi/stage_model.py --pin /opt/rsi/pins/Qwen3-14B-Base.json \
       --dest /opt/models/qwen3-14b-base --archive /nonexistent.tar \
    && rm -rf /opt/models/qwen3-14b-base/.cache

# The public pool and dev data are included as hash-checked parts, each <=19 MB.
COPY assets/ /tmp/data-parts/
RUN python3 /tmp/data-parts/unpack.py --manifest /tmp/data-parts/ASSET_MANIFEST.json \
       --manifest-sha256 34c12abf198cff6926159847679bbb8db8c0145c00f6923c112be9b35d0a3ed4 \
       --parts-dir /tmp/data-parts --dest /opt/data \
    && cp /tmp/data-parts/ASSET_MANIFEST.json /opt/rsi/ASSET_MANIFEST.json \
    && rm -rf /tmp/data-parts

COPY looped-qwen/ /opt/looped-qwen/
RUN echo '795ef39f73970dc33cae243c1cb0c0eb183273c237b013c51077b936cdfd57f9  /opt/looped-qwen/serving/qwen_dense_depth/model.py' | sha256sum -c - \
    && echo '290dc7f5ff20b1bb5aa2fb4b23684aa97b745d5ca33669b08ffd3f502d86fe89  /opt/rsi/loopback.sh' | sha256sum -c - \
    && python3 -m pip install --no-compile --no-cache-dir --no-deps --no-build-isolation /opt/looped-qwen/serving \
    && python3 -c 'import hashlib, pathlib, importlib.util; p = importlib.util.find_spec("qwen_dense_depth.model").origin; assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() == "795ef39f73970dc33cae243c1cb0c0eb183273c237b013c51077b936cdfd57f9"' \
    && python3 /opt/rsi/check_inputs.py --model-pin /opt/rsi/pins/Qwen3-14B-Base.json \
       --model-root /opt/models/qwen3-14b-base --asset-manifest /opt/rsi/ASSET_MANIFEST.json \
       --data-root /opt/data --log /var/log/rsi/image_inputs.jsonl

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
