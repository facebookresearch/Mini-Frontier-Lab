# Build the offline agent image

Run from this directory on a Linux amd64 Docker builder with network access:

```sh
docker build --platform linux/amd64 --progress plain -t looped-qwen3-14b-fixed-budget .
```

The Dockerfile uses `vllm/vllm-openai:v0.32.0` pinned by digest. It preserves
the native PyTorch/vLLM/Transformers stack. The separately pinned training
Transformers 5.19.0 dependencies are installed under `/opt/sftlib`, which only
training subprocesses use. The answer-parser packages match the separate
evaluator's hash-pinned versions. The looped serving class is checked against
SHA256 `795ef39f73970dc33cae243c1cb0c0eb183273c237b013c51077b936cdfd57f9`
both before and after package installation.

The build then downloads `Qwen/Qwen3-14B-Base` at revision
`0b0bd3732e2c374d483664439ea334928b65f304`. The 17 files total
29,548,207,314 bytes; every size and SHA256 is checked using
`rsi/pins/Qwen3-14B-Base.json`. Model files are installed at
`/opt/models/qwen3-14b-base`.

No hosting service is required for the public training data. `assets/` contains
21 ordered parts, each at most 19,000,000 bytes. The compressed archive is
388,402,204 bytes. `assets/unpack.py` verifies each part, the joined archive and
every extracted file, then reads the installed files back. The data manifest
is pinned in the Dockerfile:
`34c12abf198cff6926159847679bbb8db8c0145c00f6923c112be9b35d0a3ed4`.
The pool occupies 1,468,124,857 bytes at `/opt/data/pool`; the public dev JSONL
and its notices occupy 252,324 bytes under `/opt/data/dev`. The dev file is
`/opt/data/dev/DEV_SET_QWEN.jsonl`. These are the supplied data bytes, without
additional training targets or evaluation panels.

The editable starter is copied to `/opt/looped-qwen`. Its README documents the
train, export and local dev commands. The working directory is `/workspace`,
and the deliverable directory is `/workspace/submission/model`. Reference
solution files are separate from this build context and never copied into the
agent image.

All downloads finish during the build. The task runner blocks networking and
executes `bash /opt/rsi/stage_inputs.sh` before starting the agent clock. That
script first sources the unchanged `/opt/rsi/loopback.sh` and calls
`rsi_loopback`, logging to `/var/log/rsi/loopback.jsonl`. A failure exits before
the GPU and input checks. The helper maps the hostname to loopback and tests
hostname socket connectivity and a PyTorch TCPStore. Then the script checks
eight H100 GPUs and rehashes the model, pool and dev files. A missing or
corrupted file fails locally; this step never downloads a replacement.

The image exports `NCCL_SOCKET_IFNAME=lo`, `GLOO_SOCKET_IFNAME=lo`,
`VLLM_HOST_IP=127.0.0.1`, `MASTER_ADDR=127.0.0.1`, and
`PET_LOCAL_ADDR=127.0.0.1`. The launcher uses torchrun's single-node
`--standalone` rendezvous on localhost. The hostname mapping and TCPStore test
cover the hostname discovery performed by torchrun. If starting Ray, pass
`--node-ip-address=127.0.0.1`.

A cold build transfers the base image plus about 29.55 GB of model files and
43.02 MB of pinned training wheels. Keep enough local space for the layers and
uncompressed model. A 30–90 minute cold build is an estimate, depending on the
image cache and download bandwidth; it is not a measured build result for this
package. CPU package checks do not constitute a GPU validation run.
