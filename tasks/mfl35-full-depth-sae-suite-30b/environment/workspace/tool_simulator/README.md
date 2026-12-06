# Public toy tool simulator v1

This is a standalone, CPU-only environment for the Muse SAE data-mix proposal.
It was written from scratch from the public coordinator/Opus handoff. It has no
private grader dependency, network access, shell execution, or host-filesystem
tool. Python 3.10 or later and the standard library are sufficient.

**Publication and training status: pending Opus's leak check.** The artifact is
ready for that check; no generated task inventory or transcript is approved for
training yet. The task must ship the exact admitted artifact that the reference
uses. No GPU resource has been created by this package.

## Contract

`tool_schemas.json` is the public argument and result registry. Every call must
contain exactly `request_id`, `tool`, and `arguments`. IDs contain 1–64 ASCII
letters, digits, `.`, `_`, or `-`. Every argument object must contain exactly its
documented fields: missing and extra keys are rejected.

| Tool | Arguments | Programmatic result |
|---|---|---|
| `public_decimal_operation` | `operation`: add/subtract/multiply/divide; `left`, `right`: decimal strings | `decimal`: a canonical decimal string |
| `public_unit_scale` | `quantity`: decimal string; `from_unit`, `to_unit`: unit names | `quantity`, `unit`, `dimension` |
| `public_calendar_shift` | `date`: `YYYY-MM-DD`; `days`: integer in [-3650, 3650] | Gregorian `date` and English `weekday` |
| `public_catalog_list` | `folder`: exactly `/toy/archive`, `/toy/notes`, or `/toy/tables` | `folder` and a sorted list of three `{entry_name, entry_kind, size_bytes}` objects |

Decimal input uses an optional minus sign, 1–9 integer digits with no leading
zeros except `0`, and optionally 1–6 fractional digits. JSON numbers, exponent
notation, infinities and NaNs are rejected. Arithmetic uses a fresh precision-60
decimal context, then rounds once to 12 fractional places with half-to-even
rounding. Output has no exponent, trailing fractional zeros, or negative zero.
Division by zero is a structured error. Unit groups are length (`m`, `cm`, `km`),
mass (`g`, `kg`), and duration (`s`, `min`, `h`); conversions across groups fail.
Dates use Python's proleptic Gregorian calendar, without a time of day or
timezone. Invalid dates and overflows fail rather than clip.

The catalog is synthetic, seeded and immutable. Its three path strings are enum
labels, never OS paths. A listing returns fresh copies; callers cannot mutate
later results. Traversal, alternate path spellings and real host paths fail.

Each response has `schema: "musesae.public_toy_tools/v1"`, the request ID, and
`ok`. Success adds `result`; failure adds `error: {code, message}`. Structurally
invalid requests use a null request ID. Error strings are fixed and do not echo
arbitrary input. The CLI rejects duplicate JSON keys, nonfinite JSON constants,
and requests over 65,536 bytes, then continues with the next line.

## Seed handling

Seeds are integers from 0 through 2^63−1; booleans are rejected by the Python API.
All seeded choices use the first eight SHA256 bytes of
`musesae.public_toy_tools/v1|seed|index|domain`, interpreted as an unsigned
big-endian integer. There is no process RNG, current time, locale, filesystem
state or Python hash randomization in the result. The same seed must be passed
to the task generator and simulator so toy catalog sizes match.

Task IDs include the seed and sequence index. The sequence cycles evenly over
the four tools; slicing an index range does not change any task. Generator
version, seed, index range and artifact digest must be recorded in the eventual
run plan before Muse generations start.

## CLI and integration

Generate eight **structured task specifications** (no assistant responses):

```sh
python3 generate_tasks.py --seed 0 --count 8
```

Process model-produced JSON tool calls from standard input, one call per line:

```sh
python3 simulator.py --seed 0
```

Python callers may use `ToyTools(seed).respond(request)`. The callable
`generate_tasks.oracle_call` maps a task specification to an intended call for
CPU correctness and leak auditing only. It must not be shown to the model or
inserted as an assistant tool-call message. CLI-generated task specifications
do not contain the oracle call or its result.

The generator emits JSON task descriptions with exact numeric/calendar/catalog
parameters, not a drafted prose corpus. A data-mix runner must supply the
admitted task input and public tool schema to Muse, let Muse produce each call,
execute only that call, and let Muse produce any final response. Every assistant
message, including reasoning and the final reply, must come from the pinned
Muse model inside the experiment's 12-hour clock. Tool replies are program
outputs. No frontier-written assistant answer is included in this artifact.

This package does **not** serialize Muse ATEM messages or call a model. The
runner must use the public rendering contract/dev twins and preserve the
model's real reasoning and reply channels. No exact chat-template or transcript
compatibility claim is made here.

## Validation and leak-check handoff

Run the CPU checks from this directory:

```sh
python3 -m unittest test_simulator -v
```

They cover arithmetic and rounding, unit dimensions, leap days/calendar bounds,
strict schemas, malformed JSON recovery, seed reproducibility, index slicing,
ambient decimal-context independence, and an immutable toy catalog that does
not read host files. `CPU_TEST_RECEIPT.json` pins the tested code and the log.
`SHA256SUMS` covers every distributable file except itself and cache files.

Before publication/training, Opus must check the complete registry, generated
task inputs for the planned seed/range, and result/error formats against its
hidden material. Only Opus reports pass/fail and general guidance. Any shared
tool/schema or answer format must be justified by public dev-twin exposure;
generated task inputs require the stated n-gram and near-duplicate leak checks.
We have not performed that hidden check and have not read private material.
