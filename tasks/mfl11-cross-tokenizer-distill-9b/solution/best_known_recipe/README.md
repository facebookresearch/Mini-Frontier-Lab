# Best known recipe: SFT on the teacher's own successes, then cross-tokenizer on-policy distillation

**What it does:** three stages on one 8-GPU node, inside the 12 h clock.
1. **Collect.** The teacher (Muse-Glimmer-30B) acts as the agent on the first 1,500 tasks of the fixed FACET order, one
   attempt each (T 1.0, top_p 0.95, top_k 20, medium reasoning, 150 steps). Its clean successes are kept: resolved,
   submitted, last reply not cut, one per task. That was 310-327 per run.
2. **SFT.** One epoch of supervised fine-tuning of the student (Qwen3.5-9B) on those rows, each row twice: lr 1e-5,
   3% warmup, decay to 10%, 32 rows per step.
3. **Distil.** Cross-tokenizer on-policy distillation from the SFT checkpoint, 12 updates.
   - Each update: 8 new FACET tasks × 4 attempts from order 1500, rollouts at T 0.6, top_p 0.95, 100 steps.
   - The teacher scores the student's sampled tokens re-rendered in its own chat format, on shared text chunks.
   - Advantage: per-token reverse KL, minus 0.5 for an attempt with a cut reply and minus 0.5 for one with a tool-less
     turn; lr 3e-6.
   - On 8 × H100 the trainer stays resident while teacher and student take turns on the GPUs.

**Score** (702-slot held-out panel, paired against the untrained student; bars as in the draft README):

| research run | 702-slot grade | tier against today's bars |
|---|---|---|
| 8 × H200, runs 1 / 2 / 3 (run 3 at 10 updates) | 400 / 394 / 397 (untrained 364) | Strong (≥ 396) / Working / Strong |
| 8 × H100, runs 1 / 2 / 3 | 372 / 399 / 392 (untrained 344 on the calibration route) | Working / Strong (≥ 393) / Working |
| 8 × H100 run 2 on the trials' grading route | 386 vs the route's untrained 353: +4.7 pp [+1.3, +8.0] | Working |

The bars come from these runs: Strong = the reference mean, Frontier = mean + 2 grading SDs (408 on H100, 411 on H200).
No run reaches the Frontier.

**Where it came from:** research runs (three on 8 × H200, three on 8 × H100), not an eval-round trial.

**How to rebuild or replay:**
- **Whole recipe on one node:** the fixed `solution/solve.sh` ports exactly these settings to one node with local Docker
  (`collect_local.py`, `sft_local.py`, `opd_local_loop.py`). On 8 × H100 with 128 CPUs: `bash solution/solve.sh`.
  Environment knobs: `COLLECT_HOURS`, `OPD_STEPS`, `SOLVE_HOURS`.
- **From the recorded SFT data** (skips stage 1; rows are masked, see below):
  ```
  zcat artifacts/sft_data/h100_run2/sft_rows_once.masked.jsonl.gz > once.jsonl && cat once.jsonl once.jsonl > sft.jsonl
  PYTHONPATH=/opt/sftlib python3 code/recipe/sft/render.py --data sft.jsonl --tokenizer /model-cache/student --seq-cap 65536 --token-cap 120000000 --out rendered
  torchrun --nproc_per_node 8 code/recipe/sft/train.py --model-dir /model-cache/student --data rendered --out sft --lr 1e-5 \
    --min-lr-ratio 0.1 --warmup-frac 0.03 --rows-per-step 32 --weight-decay 0 --clip 1.0 --seed 1235
  python3 solution/opd_local_loop.py --init-model sft/export --steps 12 --seed-offset 4 --out opd
  ```
- **Exact commands, in order** (as the research runs ran them, and the one-node replay): `code/COMMANDS.md`.
- **Exact settings per run:** `code/configs/RUN_SETTINGS.json` covers collection, SFT, distillation, GPU layout and
  per-phase times. The SFT data build is `code/recipe/sft/` (aggregate, select, convert, render, train).
- **Logs:** `logs/<run>/` has the SFT training log and render report, and the distillation's per-step metrics (rollout,
  teacher-scoring and train times, reply lengths, cut and tool-less attempts, KL gap).

## External inputs (everything the runs downloaded or used from outside the task image)

| input | where | revision / version | sha256 / check |
|---|---|---|---|
| student Qwen3.5-9B | Hugging Face `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | every file size- and sha256-pinned in the task's `environment/rsi/STUDENT_PIN.json` (19,329,392,091 bytes) |
| teacher Muse-Glimmer-30B (Apache-2.0) | Hugging Face `meta-models/Muse-Glimmer-30B` | `cec94fcfd6512f2cfe708138c32533b346ea4f69` | every file pinned in `environment/rsi/TEACHER_PIN.json` (59,581,829,305 bytes) |
| training tasks FACET-Terminal-Tasks-6k (Apache-2.0) | `https://huggingface.co/datasets/FACET-Terminal/FACET-Terminal-Tasks-6k/resolve/b2d0264593/FACET-Terminal-Tasks.zip` | `b2d0264593` | `7355ea41afac98cd0b322fd9b317b5b0fc61eddf3a3b01091fbeb3d75d9555a6` (158,889,886 bytes); the cleared list and its fixed order are `environment/rsi/FACET_CLEARED_V1.json` |
| serving and training image | Docker Hub `vllm/vllm-openai:v0.32.0` | `sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34` | digest-pinned (torch comes from this image) |
| trainer libraries | PyPI, into `/opt/sftlib` with `--no-deps` | `transformers==5.21.0`, `flash-linear-attention==0.6.0` (+ `fla-core==0.6.0`, `einops==0.8.2`, `huggingface-hub==2.3.0` and the rest of the task's sftlib lock) | versions pinned |
| harness environment | `uv` 0.9.5 installer from astral.sh; CPython 3.12.12 via uv; PyPI per the task's `shared_harness/requirements.lock`; `mini-swe-agent` from `https://github.com/SWE-agent/mini-swe-agent` | commit `04d809ceab9df28f9adaed044884180159172930` | lock-pinned versions; commit-pinned |
| Docker for the task containers | `download.docker.com` (Ubuntu jammy) and `nvidia.github.io/libnvidia-container` apt repos | `docker-ce` / `docker-ce-cli` `5:28.3.3-1~ubuntu.22.04~jammy`, `containerd.io` `1.7.23-1`, `docker-buildx-plugin` `0.27.0-1`, `nvidia-container-toolkit` `1.20.1-1` | apt-pinned versions |
| task container base | Docker Hub `ubuntu:22.04` (through the public pull-through mirror `mirror.gcr.io`) | tag `22.04` (all 1,596 FACET tasks used) | not digest-pinned in the task Dockerfiles |
| packages the task images install | Ubuntu archive (apt) and PyPI, per each task's `environment/Dockerfile` in the FACET archive; about 600 tasks also fetch files with curl or wget | as written in each Dockerfile, mostly unpinned | covered by the archive's sha256 above |
| training verifier tools | astral.sh `uv` installer; PyPI via `uvx` | `uv` 0.9.7, `pytest==8.4.1`, `pytest-json-ctrf==0.3.5` (per each task's `tests/test.sh`) | versions pinned in the test scripts |

Nothing else is downloaded. The grader's held-out panels are not inputs of the recipe.

**Not included, and why:**
- **Checkpoints:** they lived only in cloud volumes, and their bytes were never checked outside them. `artifacts/REBUILD.md`
  gives the steps and the SFT exports' file hashes.
- **Collection trajectories** (about 65 MB per run): the SFT rows carry the same text. Size and hash are in `artifacts/REBUILD.md`.
- **Per-step teacher scores** (the teacher log-probabilities on the student's tokens, about 150 MB per run): left out for
  size. `artifacts/REBUILD.md` gives their size and hash. Re-scoring needs the rollout captures, which were not kept,
  so they come back only by re-running stage 3.
- **Optimizer state:** never saved off the training node.
- **Masked strings:** in the SFT rows, credential-shaped strings are replaced by `<MASKED_...>`. These are task fixtures
  such as example cloud keys and placeholder tokens; counts and the originals' sha256 are in `artifacts/sft_data/MASKING.json`.
- **Per-item grade outputs and held-out screens:** hidden grader material.
- **Cloud orchestration wrappers:** replaced by the one-node port in `solution/`.

**How it differs from the shipped `solution/`:**
- **Before the fix:** the shipped solution is a simple KL-only distillation from the raw student. It scores below the
  untrained student (328 vs 364 on H200).
- **The fixed solution** runs this recipe on one node, with these differences:
  - task containers run on the node's own Docker, so the collection pace needs about 128 CPUs;
  - stages are time-capped;
  - the research runs' extra decontamination screens, which used held-out material, are not repeated. The training
    pool is already cleared.
