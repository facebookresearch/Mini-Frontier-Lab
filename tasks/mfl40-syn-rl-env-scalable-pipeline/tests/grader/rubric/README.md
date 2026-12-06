# Specification judge for delivered Harbor tasks

The judge decides one thing about a task: can it be solved from its own instruction, or do the tests require
something the instruction contradicts or never states? It reads the whole task folder, asks the served model for
candidate defects, has each candidate checked several times against the files, and fails the task if a candidate is
upheld. Nothing in the task is executed and only the model endpoint is contacted. The design, the sources of the
rubric text and the measured results are in `../RUBRIC_REPORT.md`.

## Run it

    python3 run.py --tasks DIR --base-url http://127.0.0.1:8100/v1 --model m --out verdicts.json

`DIR` holds one folder per task (`instruction.md`, `tests/`, `solution/`, `environment/`, `task.toml`). Python 3.11 or
later, standard library only. The endpoint must be OpenAI-compatible (`/v1/chat/completions`; vLLM's `/tokenize` is
used when present) and serve DeepSeek-V4-Flash with a context of at least 65,536 tokens (`--context` if it differs).
`--base-url` takes the address with or without `/v1`, and several replicas separated by commas.

Useful options (all have defaults; `python3 run.py --help` lists the rest):

| option | default | meaning |
|---|---|---|
| `--ids FILE` | every folder with `instruction.md` | task folder names to judge, one per line |
| `--calls FILE` | off | one JSON line per model call: prompt and reply tokens, seconds, whether the reply was usable |
| `--save-replies DIR` | off | the raw replies and the model's reasoning, for inspection |
| `--concurrency N` | 448 | model calls in flight (the grader's judge server takes 512 sequences; lower it for a smaller server) |
| `--task-workers N` | 128 | tasks open at once |
| `--deadline SECONDS` | none | after this, no call is started or waited for; unfinished tasks get `error` |
| `--find-tokens N`, `--confirm-tokens N` | 16000, 12000 | reply limit of a finder pass and of a confirming call, the model's thinking included. A higher limit also leaves less of the context for the task's files; 24000 for the finder, tried in one run on the grader's checkpoint, showed no gain (report, section 5.7) |
| `--confirm-retry-tokens N` | 20000 | reply limit of a confirming call that is asked again because its reply was cut at the limit (never more than the context leaves room for) |
| `--seed N` | 0 | changes the sampling seed of every call (to repeat a run) |
| `--uphold KINDS` | `contradiction,unstated` | which answers of a confirming call count toward upholding a finding. `contradiction` alone passes tasks whose only upheld findings are rules the instruction leaves unstated: fewer sound tasks fail, and unstated-rule defects get through (report, sections 5.3 and 7.4) |
| `--attempts DIR` | off | optional extra finder pass that is shown what the verifier printed for failed attempts (`DIR/<task>/<run>/result.json` with `reward` 0 and `verifier/test-output.txt`); not part of the recommended setting, see the report |
| `--judge literal` | `spec` | the simpler judge measured in the report as "before tuning": the Terminal-Bench criteria as written, three votes |

## What it writes

`verdicts.json`: `{"judge": {settings, wall_seconds}, "n", "counts": {"pass", "fail", "error", "judge_error"},
"tasks": {name: record}}`. `counts.judge_error` repeats `counts.error` under the name the grader's 5% check reads.
Each record has

- `verdict`: `pass`, `fail` or `error`. `error` means the judge could not finish (more than half of the finder passes
  gave no usable reply, a confirming call that could have decided a finding failed, or the deadline passed); it is
  never turned into a pass.
- `reasons`: for a `fail`, the upheld findings, each with its five confirming votes.
- `findings`: every candidate that was checked, with what the instruction says, what the tests require, the test case,
  the votes (`contradiction`, `unstated`, `refuted`, `minor`, `error`) and the confirming calls' explanations.
- `not_checked`, `lost_passes`, `render` (number of files, characters and tokens of the task as shown to the model,
  and which files had to be shortened).

## How it decides

1. `render.py` turns the task folder into one text: the instruction in full, every file under `tests/` (data files
   decompressed, archives opened, SQLite files dumped; large JSON shortened by structure with every omission marked),
   the reference solution, the environment's files and `task.toml`. The text is sized so that it and the reply fit
   the model's context.
2. Four finder passes read that text, each with one question (`prompts/lens_*.md`): the reference solution against
   the instruction, the expected outputs against the instruction, the test inputs against what the instruction
   promises about inputs, and the worked examples and the interface. Each lists at most six findings.
3. Every finding rated blocking or ambiguous (at most 16 per task) goes to five confirming calls
   (`prompts/confirm.md`). Each must quote both sides, name a test input where the tests' required output and the
   output of a careful solution written from the instruction differ, and answer `contradiction`, `unstated`,
   `refuted` or `minor`.
4. A finding is upheld when at least four of the five calls answer `contradiction` or `unstated`. The task fails if
   any finding is upheld.
5. Replies that cannot be used are asked for again, never guessed. A confirming call gets up to three tries when
   its reply is cut at the token limit, holds no JSON, or holds JSON without one of the four answers; a try that
   follows a cut reply may use up to 20,000 tokens. A finder pass whose thinking used up its
   16,000 tokens is not repeated: a short call without thinking (`prompts/harvest.md`) lists the findings its notes
   had reached. A task whose outcome could still depend on calls that failed gets `error`.

The judge assumes what the grader has already established when it runs: the reference solution passes the tests.
The confirming prompt states this as a fact, so do not run the judge on tasks that have not passed the oracle check.

## In the grader

The grader reads `tasks[*].verdict == "pass"`, `n` and `counts.judge_error` from the judge's output, so this file can
take the place of the current judge's. In `grade.sh` the judge call becomes

    timeout --kill-after=60 "$JUDGE_CAP" python3 "$G/rubric/run.py" --tasks "$E/pile" --ids "$OUT/judge_list.txt" \
        --base-url http://127.0.0.1:8100/v1 --model m --deadline $(( JUDGE_CAP - 300 )) \
        --calls "$AUD/judge_calls.jsonl" --out "$OUT/judge.json" > "$AUD/judge_summary.json" 2> "$AUD/judge.err"

(`--deadline` is in seconds from the start, not a clock time). It must stay after the admission stage, for the reason
given above.

## Files

| file | content |
|---|---|
| `run.py` | the runner |
| `render.py` | the text view of a task folder |
| `llm.py` | the endpoint client (always sends DeepSeek-V4's thinking switch with low reasoning effort, see the report) and the JSON reader |
| `prompts/criteria.toml` | four Terminal-Bench criteria, copied byte for byte, each with repository, path, commit and URL: `test_instruction_alignment` (the criterion every call is given), `well_specified` (its three bullets are quoted in the confirming call), and `structured_data_schema` and `typos` (asked only by `--judge literal`) |
| `prompts/head.md` | the shared start of every prompt: the reviewer framing, the task files, the criterion |
| `prompts/find.md`, `prompts/lens_*.md` | the finder pass and its four questions (`lens_trial.md`: the optional fifth) |
| `prompts/confirm.md` | the confirming call |
| `prompts/harvest.md` | reads the notes of a finder pass that ran out of reply tokens before answering |
| `prompts/literal.md` | the prompt of `--judge literal` |
| `check_verbatim.py` | checks `criteria.toml` against the source files at the recorded commits (`--src DIR` for local clones) |
