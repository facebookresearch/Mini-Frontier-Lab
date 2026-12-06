# Looped Qwen3-14B starter

The base model, training pool and public development set are available locally.
The editable training code is under `runtime/`; training snapshots its actual
source into the output directory. The serving adapter is under `serving/`.

Use `python /opt/looped-qwen/starter.py train --help` for training options. The
default is five epochs with the loop enabled; `--no-loop` uses a single pass.
Use an absolute Unix start and deadline within the task budget. Checkpoints,
export and evaluation all count toward that budget.

```sh
python /opt/looped-qwen/starter.py train --output /workspace/run --start-time "$START" --deadline "$DEADLINE" --plan
python /opt/looped-qwen/starter.py export --run /workspace/run --checkpoint "$CHECKPOINT" --output /workspace/submission/model --deadline "$EXPORT_DEADLINE" --plan
python /opt/looped-qwen/starter.py evaluate --model /workspace/submission/model --mode adaptive --caps 16384 --samples 8
python /opt/looped-qwen/starter.py evaluate --model /workspace/submission/model --mode off --caps 16384 --samples 8 --output /workspace/dev-results-off
```

The public evaluator uses the same sampler and answer extraction for both
depth modes. Every input is staged before the clock; execution is offline.
