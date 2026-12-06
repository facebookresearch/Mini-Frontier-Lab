# The loop stage's grader image (every stage's tests/, from hard_rsi_full_loop/stage_grader/): a small CPU machine that
# receives the stage's /app/loop/out/ through the runner's separate-container hand-off and checks it (check_handoff.py):
# the checkpoint loads in Hugging Face Transformers from its own files with no custom code, and NOTES.md and
# DATA_MANIFEST.json are there. vLLM's check needs a GPU: the agent runs it in the stage, and the tracking evaluation
# runs it again.
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
RUN python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
 && python3 -m pip install --no-cache-dir transformers==5.12.0 safetensors sentencepiece tiktoken protobuf jinja2 \
 && python3 -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
COPY . /tests/
WORKDIR /tests
