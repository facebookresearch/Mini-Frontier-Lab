# Golden check of agentic-rl-mix-35b-moe-v2: 4 epochs of supervised fine-tuning, then version 1's golden RL recipe

Written by the task's `solution/golden/solve.sh` (a calibration oracle, not an agent's work). The checkpoint is
`/model-cache/base` (Qwen/Qwen3.5-35B-A3B-Base at 0f081307) after two stages, both run by `../train.sh`:

| Stage | What | Files |
|---|---|---|
| 1. Supervised fine-tuning | the 857 supplied trajectories rendered with the base's tokenizer and chat template (sequence cap 65,536, token cap 150M), `/app/sft/train_moe.py` on 8 GPUs: 4 epochs (113 updates), lr 1e-5 (cosine to 0.1x after a warm-up of max(3% of the steps, 5) steps), 32 rows per step, clip 1.0, AdamW betas (0.9, 0.95), no weight decay, seed 1234, the chat format of `/app/sft/posttrain_files` as the export's overlay. These are the task's fixed post-training settings with 4 epochs instead of 2 (the solution's `sft` variant with 4 epochs). The export stays in `$WORK/sft/run/export` (default `/app/work/repro`) | `../data/sft/` (the rows, `SOURCES.json`, `ROWS.jsonl`: `/app/sft/data` byte for byte) |
| 2. GRPO | version 1's golden solution, Claude Fable 5.2 + Claude Code's pushforward round-32 recipe: verl e0760d7a, Megatron TP2/EP8 colocated with 4 vLLM TP2 rollout replicas, asynchronous trainer, 50 steps of 54 prompts x 8 samples on frozen rows of seven environments, constant lr 2e-6, no KL, clip 0.2/0.28; then the export of step 50 into the stage-1 export's layout (MTP head, `config.json`, tokenizer files and chat template from it) | `rl/train.sh` and `rl/recipe/` (version 1's delivered files byte for byte; `rl/recipe/README.md` is that recipe's own report), `../data/rl/` (its frozen rows, byte for byte) |

**How stage 2 runs.** Version 1's `train.sh` takes its folders from its own location (`recipe/`, `data/`, and
`checkpoint/` for the export) and its model from `MODEL` and `START` (both default to `/model-cache/start`, version 1's
post-trained start, which this machine does not have). `../train.sh` builds a view, `$WORK/rl_view`, with links
`train.sh -> recipe/rl/train.sh`, `recipe -> recipe/rl/recipe` and `data -> data/rl`, runs it with
`MODEL=START=$WORK/sft/run/export`, and moves the export from `$WORK/rl_view/checkpoint` to `../checkpoint`. Version 1's
text (its `train.sh` comments, its README) says `/model-cache/start` where this delivery uses the stage-1 export.

**Re-running `../train.sh`** skips stage 1 when `$WORK/sft/STAGE1_DONE` exists and skips the GRPO steps when step 50 is
saved under `$WORK/ckpt/mix`, so a second run after an interruption past step 50 only exports (as version 1's does).

**What this delivery does not re-run.** The frozen RL rows were built in version 1 from its staged environments, using
one sample of version 1's start checkpoint per candidate prompt and terminal task (problems it did not solve quickly;
`rl/recipe/build_data.py`, `rl/recipe/screen.py`; outcomes in `../data/rl/screen.jsonl` and `term_screen.jsonl`), not
from this run's stage-1 export. **Version 2 screens its RL pools against the MATH and APPS test sets; version 1's rows
predate that screen:** 285 of the 512 code_contests rows and 12 of the 384 DAPO rows in `../data/rl/train.parquet` (231
and 12 of the 2,700 rows of steps 1-50) match rows version 2 leaves out of `/app/envs`
(`/opt/rsi/ENVS_SCREEN.json`, `public_test_screen`). Licences of the rows: `../data/rl/LICENSES.md`,
`../data/sft/SOURCES.json`.

**Records of this run** (added after the format check): `oracle_run/` holds stage 1's renderer and trainer summaries
and per-step metrics, the format check, the three weight distances (the checkpoint from the base, the stage-1 export
from the base, the checkpoint from the stage-1 export) and the oracle script; everything else is in
`/var/log/rsi/oracle`.
