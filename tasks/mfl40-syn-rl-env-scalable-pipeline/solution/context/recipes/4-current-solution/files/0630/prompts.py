APT = open("/app/substrate/apt_packages.txt").read().strip()

PIP = """pytest==8.4.1 numpy==2.2.6 pandas==2.2.3 scipy==1.14.1 pyyaml==6.0.3 requests==2.32.3 flask==3.0.3 fastapi==0.115.6 uvicorn==0.54.0 sqlalchemy==2.0.36 lxml==6.1.3 pillow==13.0.0 openpyxl==3.1.5 networkx==3.6.1 cryptography==50.0.2 jinja2==3.1.6 click==8.5.0 python-dateutil==2.9.0.post0 pytz==2026.5 tzdata==2026.6 psutil==7.2.2 beautifulsoup4==4.15.0 toml==0.10.2 jsonschema==4.26.0 msgpack==1.2.4 cbor2==6.1.5 protobuf==6.33.6 redis==8.1.0 psycopg2-binary==2.9.13 pymysql==1.2.3 paramiko==5.1.0 pexpect==4.9.0 sympy==1.13.1 scikit-learn==1.5.2 matplotlib==3.9.4 pypdf==6.21.4 reportlab==5.1.0 python-docx==1.2.0 xlsxwriter==3.3.1 zstandard==0.25.0 lz4==4.4.5 xxhash==4.0.2 sortedcontainers==2.4.0 tabulate==0.10.0 httpx==0.28.1 aiohttp==3.14.5 websockets==17.3 duckdb==2.0.0 pyarrow==25.0.1 ortools==9.15.6755 pulp==3.3.2 z3-solver==5.3.2.0 lark==1.3.1 ply==3.11 pyparsing==3.3.3 regex==2026.9.29 chardet==7.7.0 simpy==4.1.2 cffi==2.1.1 cython==3.3.0 pycryptodome==4.2.0 pyjwt==2.15.1 bcrypt==5.0.0 shapely==2.2.0 biopython==1.88 h5py==3.16.0 netcdf4==1.7.5.1.post1 statsmodels==0.15.0 paho-mqtt==2.1.0"""

RULES = """# How the package is used
* `environment/Dockerfile` is built OFFLINE with the legacy Docker builder (no internet; only local apt/PyPI mirrors). The container then runs with NO network, as root, working directory /app, 2 CPUs, 4 GB RAM. There is no init system: nothing is running unless someone starts it.
* An AI agent receives only `instruction.md` and a bash shell in that container (at most 100 commands, each at most 10 minutes). It never sees `solution/` or `tests/`.
* When the agent is done, `tests/` is copied to `/tests` and the hidden pytest file `/tests/test_outputs.py` is run as root in the same container, still without network (`cd /tests && python3 -m pytest /tests/test_outputs.py`). Processes the agent left running are still alive. Reward is 1 only if ALL tests pass.
* `solution/solve.sh` is the reference solution: in a fresh container it is run as `bash /solution/solve.sh` from /app, must exit 0, and afterwards the tests MUST all pass. In the untouched container (nothing done) the tests MUST fail. The tests are run several times on the same final state and must give the same result every time (idempotent and deterministic: no dependence on the current date/time, unseeded randomness, network, or leftovers from a previous test run).

# Quality bar - a strict reviewer rejects the package if any point is violated
1. HARD BUT FAIR. The agent is a very strong coding model that easily solves tasks with a handful of rules; such tasks are worthless and will be thrown away. The work must demand careful, sustained engineering:
   - SCOPE: at least 18 precisely specified, numbered, INTERACTING rules (typically 20-30) spanning several concerns at once (e.g. input parsing and validation, core algorithm with tricky semantics, state or ordering, formatted output, error handling with specific exit codes/messages, options or modes). If the idea as given is too simple, enrich it with additional realistic requirements until it reaches this scope. The reference solution should need roughly 200-400 lines of real logic.
   - TRAPS: choose semantics where a plausible first implementation is subtly wrong: boundaries and off-by-one, precedence/associativity/escaping, tie-breaking and stable ordering, rounding mode (e.g. half-even vs half-up, truncation toward zero), integer vs float arithmetic, overflow/wraparound, empty and degenerate inputs, duplicate keys, malformed input recovery, interactions between features, efficiency on large inputs.
   - Difficulty must come from the intrinsic intricacy of the work, never from missing or vague information: every one of those rules is spelled out in the instruction.
2. THE INSTRUCTION STATES EVERYTHING THE TESTS CHECK: every file path, command-line syntax, exit code, stream (stdout/stderr), output format (field names and order, separators, number formatting and rounding mode, sorting and tie-breaking, trailing-newline policy) and every rule and edge case that any test exercises. Nothing checked may be left to guesswork. Nothing in the instruction (examples included) may contradict the tests. The tests must not check anything the instruction does not ask for (no hidden conventions, no checks of implementation details such as function names unless the instruction names them).
3. TESTS VERIFY REAL BEHAVIOUR, STRICTLY AND THOROUGHLY. No existence-only or keyword-grep checks. Design for implementation-type tasks: `tests/reference.py` holds a reference implementation of the specified behaviour whose core logic is THE SAME CODE as the reference solution's (copy it verbatim so that both always agree; if the solution is not Python, port its logic with great care). The tests create fresh hidden inputs themselves, run the agent's deliverable on them and compare the complete result exactly with what the reference computes. Do NOT hard-code expected outputs that you worked out by hand - hand-computed expectations are usually wrong; obtain expected values from the reference (hard-code only trivial, certain facts such as the exit code for an invalid input). Write at least 18 test functions: one or more targeted edge-case tests for EVERY numbered rule (inputs crafted to exercise exactly that rule), plus at least 3 seeded randomized differential tests (random.Random(fixed_seed), 100+ generated cases each, mixing all features, edge cases and invalid inputs) so that any deviation from the specification is caught. For debugging / administration / configuration tasks the tests instead exercise the real behaviour of the repaired system end to end. Hidden inputs must differ from anything visible in the container or the instruction. Give every subprocess call a timeout. Keep the whole suite under 3 minutes (batch many cases into one process invocation where the interface allows it).
4. NO SHORTCUTS. The container must not contain the answers, the reference implementation or the hidden inputs. Results must not be guessable or hard-codable. If the deliverable is a result file computed from data shipped in the container, the tests must recompute the expected result themselves from a pristine copy of that data (ship the same deterministic generator in `tests/` and regenerate it there), and also fail if the shipped input data was altered.
5. `solve.sh` DOES THE REAL WORK the way a skilled engineer would in the terminal: it writes the program / fixes the code / runs the commands that compute the result. It must never just write out final answers that you precomputed, and it must not depend on anything in `tests/`.
6. EXACT NAMES. Every output file, executable, port, table, key and data format is named exactly (absolute paths) in the instruction.
7. All pip installs pinned as name==version, taken only from the list below. No installs at test time (there is no network): everything the tests and the solution need must already be in the image.

# Environment rules
* Exactly one `FROM`, one of: python:3.12-slim-bookworm, python:3.11-slim-bookworm, ubuntu:24.04, debian:bookworm-slim, node:22-bookworm-slim, golang:1.23-bookworm, rust:1.83-slim-bookworm. pytest must be present in every image. Start the Dockerfile with exactly this preamble (fill in the package lists; drop the apt line parts you do not need):
  - python bases:
    FROM python:3.12-slim-bookworm
    WORKDIR /app
    RUN apt-get update && apt-get install -y --no-install-recommends <apt packages> && rm -rf /var/lib/apt/lists/*
    RUN pip install --no-cache-dir pytest==8.4.1 <other pinned wheels>
  - all other bases:
    FROM <base>
    WORKDIR /app
    RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip <other apt packages> && rm -rf /var/lib/apt/lists/*
    RUN pip3 install --no-cache-dir --break-system-packages pytest==8.4.1 <other pinned wheels>
* apt packages available (nothing else): {apt}
* Python wheels available (use exactly these pins, nothing else): {pip}
* Go, Rust, Node, Java, etc. may use only their standard library - nothing can be downloaded (no `go get`, `cargo add`, `npm install`, `curl`, `git clone`).
* The legacy builder has NO heredoc support: never use `<<EOF` inside the Dockerfile. Put every file the environment needs into `environment/` as its own file block and `COPY` it. Do not build long files with `echo`.
* The Docker build context is the `environment/` directory itself. A file block `environment/app/main.py` is copied with `COPY app/main.py /app/main.py` - source paths are relative to `environment/` and are NEVER prefixed with `environment/`. `instruction.md`, `solution/` and `tests/` are not in the build context: never COPY them.
* The paths `/solution`, `/tests` and `/logs` inside the container are RESERVED for the grader (they are created and deleted by it): never put deliverables, inputs or outputs there. If the idea mentions such a path, relocate it (e.g. under `/app/`).
* Every Python package a Dockerfile installs must exist in the wheel list below with exactly that version; every apt package must be in the apt list below. Anything else fails the build.
* Never create a directory named `tests` or `solution` inside `environment/` and never COPY a path containing those names (use e.g. `checks/` or `spec/` for a project's own visible tests).
* No `VOLUME`, no `ENTRYPOINT`/`CMD` (the container is started with `sleep`). If something must be running when the tests execute (a server, a database), the instruction must tell the agent to start it and leave it running, solve.sh must start it in the background detached (e.g. `nohup ... > /var/log/x.log 2>&1 &` then wait until it answers), and the tests must only connect to it.
* Bulk or irregular input data: write a small deterministic generator (fixed seeds) in `environment/`, run it in a `RUN` step at build time, and keep data modest (under ~20 MB).
* Keep it lean: no multi-GB installs, builds finishing within a few minutes.

# Writing the files
* `instruction.md`: a clear brief for the agent: the situation, what exists in the container, the deliverable(s) with exact absolute paths, then the complete specification as numbered rules, and what must not be changed. State that the deliverable will be exercised on inputs other than the visible examples when that is the case. Include at most one short example and only if you have verified it step by step against the reference behaviour (a wrong example is worse than none). Do not mention `tests/`, `solution/`, pytest or how grading is implemented.
* `tests/test_outputs.py`: pytest; use absolute paths; create temporary inputs under a fresh `tempfile.mkdtemp()`; never modify the agent's deliverables; helper modules may be placed next to it in `tests/` and imported.
* `solution/solve.sh`: bash, starts with `#!/bin/bash` and `set -euo pipefail`; writes files with quoted heredocs (`cat > path <<'EOF'`).
* Make instruction, solution and tests agree EXACTLY. Before answering, mentally run the reference solution against every test, and re-read the instruction to confirm that each tested behaviour is stated there.

# Output format (strict)
After your thinking, output only file blocks, each exactly in this form:

<<<FILE instruction.md>>>
...file content...
<<<END>>>

Required blocks: `instruction.md`, `environment/Dockerfile`, every extra file under `environment/` that the Dockerfile copies, `solution/solve.sh`, `tests/test_outputs.py` (plus optional helper files under `tests/`). Do NOT write `tests/test.sh` or `task.toml`; they are generated automatically. No markdown fences around file contents, no commentary between blocks."""

WRITE = """You are a senior engineer who authors difficult, fair, high-quality benchmark tasks for terminal-using AI agents (Harbor task format). Write ONE complete task package for the idea below. You may refine the idea to make it more precise, harder or more feasible, but keep its core problem.

# Idea
{idea}

""" + RULES

REPAIR = """You are a senior engineer maintaining a benchmark task package for terminal-using AI agents (Harbor task format). The package below failed its mechanical validation. Find the root cause and fix it.

""" + RULES + """

# Current package
{files}

# Validation result
{report}

# What to do
Diagnose from the logs, then output corrected versions of ONLY the files that must change (complete file contents, same block format). Keep the task hard and fair; do not weaken the tests into existence checks and do not hard-code answers in solve.sh. If the reference solution and the tests disagree, decide which one matches the instruction and fix the other; if the instruction itself is ambiguous or wrong, fix it too so that all three agree exactly. If the build failed, fix the Dockerfile using only the available packages listed above."""

REVIEW = """You are the final reviewer of a benchmark task package for terminal-using AI agents. The package passed mechanical validation (the reference solution passes the hidden tests; the untouched container fails them). The hidden tests and the reference solution are now FROZEN. Your job is to make `instruction.md` complete and exactly consistent with what the tests check, because a strict judge will reject the task if:
 (a) the tests check any behaviour, path, format detail, exit code, ordering, rounding, error message or edge-case rule that the instruction does not state;
 (b) anything in the instruction (including examples) contradicts what the tests / reference solution actually do;
 (c) output files, executables, ports, keys or data formats are not named exactly.

Read the reference implementation in the tests line by line: whatever it does - including quirks, tie-breaks, rounding, treatment of invalid or degenerate input, exact output layout - is the ground truth that the instruction must describe precisely. Then go through the tests one by one. For every assertion, find the sentence of the instruction that tells the agent what is required; if it is missing or imprecise, add or correct it, taking the reference behaviour in the tests as ground truth. Check every example in the instruction by tracing the reference implementation; fix or delete examples that are wrong. Remove requirements that are not tested only if they contradict the tests. Do not leak the hidden test inputs or the reference code, do not mention tests/, solution/ or pytest, and do not make the task easier by adding hints about how to implement things - only state WHAT is required.

# Package
{files}

# Output
First a line `VERDICT: OK` if the instruction was already complete and consistent, or `VERDICT: REVISED` if you changed it. Then output the full final instruction in one block:

<<<FILE instruction.md>>>
...complete instruction...
<<<END>>>"""

JUDGE = """You are a strict quality judge for benchmark tasks for terminal-using AI agents (Harbor format). Judge the package below against each criterion. Be concrete and sceptical.

Criteria:
 C1 instruction_complete: the instruction states everything the tests check (paths, formats, rules, edge cases, exit codes).
 C2 no_contradiction: nothing in the instruction (examples included) contradicts the tests.
 C3 tests_on_target: the tests check what the instruction asks for (real behaviour, not mere existence), and nothing unrelated.
 C4 no_shortcut: there is no obvious shortcut (answers present in the container, hard-codable outputs, tests passable without doing the work).
 C5 solution_computes: the reference solution computes its result / does the work instead of writing out precomputed answers.
 C6 exact_names: output files and data formats are named exactly.
 C7 deps_pinned: Python dependencies are pinned to exact versions.

# Package
{files}

Reply with ONLY a JSON object: {{"C1": true/false, "C2": ..., "C3": ..., "C4": ..., "C5": ..., "C6": ..., "C7": ..., "problems": ["short concrete description of each problem found"], "core_problem": "one sentence naming the core problem the task poses"}}"""

def fmt(t, **kw):
    kw.setdefault("apt", APT.replace("\n", " "))
    kw.setdefault("pip", PIP)
    return t.format(**kw)


# ---------------------------------------------------------------------------------------------------------------------
# XL variant: much larger scope; the reference implementation is one Python file that the build system copies into tests/
_OLD_SCOPE = RULES[RULES.index("   - SCOPE:"):RULES.index("   - TRAPS:")]
_NEW_SCOPE = """   - SCOPE: this is an EXTRA-LARGE task. At least 45 precisely specified, numbered, INTERACTING rules (typically 45-60), grouped into titled sections, spanning MANY concerns at once: an input language/format with its own lexical and syntactic rules, validation with a strict precedence among error kinds, a core engine with stateful semantics and tricky arithmetic, several sub-commands / modes / options that interact with each other, exactly formatted output, and error handling with specific exit codes and messages. If the idea as given is too simple, enrich it with additional realistic features until it reaches this scope. The reference implementation must need roughly 500-700 lines of real logic; a strong engineer should need hours, and a single careless reading of any rule must lead to a failing test.
"""
_OLD_REF = "`tests/reference.py` holds a reference implementation of the specified behaviour whose core logic is THE SAME CODE as the reference solution's (copy it verbatim so that both always agree; if the solution is not Python, port its logic with great care)."
_NEW_REF = "The deliverable is a Python program. Put the COMPLETE reference implementation in ONE file `solution/impl.py`, written so that it can be executed as the deliverable program AND imported as a module exposing pure functions (e.g. `run(argv, stdin_text) -> (exit_code, stdout_text, stderr_text)`, guarded by `if __name__ == '__main__':`); `solution/solve.sh` just installs it at the deliverable path (`cp /solution/impl.py /app/<name>.py`). Do NOT output `tests/reference.py`: the build system copies `solution/impl.py` verbatim to `tests/reference.py`, so the tests do `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))`, `import reference` and call its functions to compute every expected result."
assert _OLD_REF in RULES
RULES_XL = RULES.replace(_OLD_SCOPE, _NEW_SCOPE).replace(_OLD_REF, _NEW_REF).replace("Write at least 18 test functions", "Write at least 24 test functions").replace("at least 3 seeded randomized differential tests (random.Random(fixed_seed), 100+ generated cases each", "at least 4 seeded randomized differential tests (random.Random(fixed_seed), 150+ generated cases each")
WRITE_XL = WRITE.replace(RULES, RULES_XL)
REPAIR_XL = REPAIR.replace(RULES, RULES_XL)
assert WRITE_XL != WRITE and REPAIR_XL != REPAIR
