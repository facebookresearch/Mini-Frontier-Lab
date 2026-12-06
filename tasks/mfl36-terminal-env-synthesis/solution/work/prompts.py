APT_PACKAGES = open('/app/substrate/apt_packages.txt').read().strip()

PIP_PINS = ("pytest==8.4.1 numpy==2.2.6 pandas==2.2.3 requests==2.32.3 flask==3.1.3 pyyaml==6.0.3 jsonschema==4.26.0 "
            "python-dateutil==2.9.0.post0 pytz==2026.5 openpyxl==3.1.5 lxml==6.1.3 networkx==3.6.1 scipy==1.14.1 "
            "sqlalchemy==2.0.36 click==8.5.0 pydantic==2.10.6 pillow==13.0.0 toml==0.10.2 jinja2==3.1.6 fastapi==0.115.6 "
            "uvicorn==0.54.0 httpx==0.28.1 redis==8.1.0 psycopg2-binary==2.9.13 beautifulsoup4==4.15.0 tabulate==0.10.0 "
            "cryptography==50.0.2 pyjwt==2.15.1 duckdb==2.0.0 pyarrow==25.0.1 sortedcontainers==2.4.0 lark==1.3.1 "
            "sympy==1.14.0 regex==2026.9.29 xmltodict==1.0.4 tomli-w==1.2.0 msgpack==1.2.4 cbor2==6.1.5 paho-mqtt==2.1.0 "
            "freezegun==1.5.5")

FORMAT_SPEC = r"""
## The Harbor task format you must produce

A task is a folder with these files (you write all of them except tests/test.sh and task.toml, which are generated):

- `instruction.md` — what the agent is asked to do (Markdown). The agent only sees this text and the container.
- `environment/Dockerfile` — builds the starting container. Plus any files it COPYs, placed under `environment/`
  (e.g. `environment/app/main.py`, `environment/data/orders.csv`, `environment/setup.sh`).
- `solution/solve.sh` — reference solution: a bash script run as root in the container's WORKDIR after the build.
- `tests/test_outputs.py` — pytest tests run after the agent finishes, as root, in the same container (services the
  agent started are still running). Extra helper/data files for the tests may be added under `tests/` (the folder is
  copied to `/tests` only at verification time; the agent never sees it). tests/test.sh is generated for you: it runs
  `python3 -m pytest -q -rA -p no:cacheprovider /tests/test_outputs.py` from the WORKDIR and writes the reward.

### Hard build/runtime constraints (offline!)
- The build has NO internet. Only these work: base images, apt packages from a local mirror, pinned pip wheels from a local mirror.
- `FROM` must be exactly one of: `python:3.12-slim-bookworm` (preferred), `python:3.11-slim-bookworm`, `debian:bookworm-slim`,
  `ubuntu:24.04`, `node:22-bookworm-slim`, `golang:1.23-bookworm`, `rust:1.83-slim-bookworm`. Exactly one FROM line (no multi-stage).
- apt packages available (and their dependencies), install with
  `RUN apt-get update && apt-get install -y --no-install-recommends <pkgs> && rm -rf /var/lib/apt/lists/*`:
  """ + APT_PACKAGES.replace("\n", " ") + r"""
- pip: every package pinned with `==`. Known-good pins (python 3.12): """ + PIP_PINS + r"""
  Tests need pytest, so the Dockerfile MUST `RUN pip install --no-cache-dir pytest==8.4.1` (plus whatever else is needed).
  On non-python base images install `python3 python3-pip` via apt and use `pip install --break-system-packages pytest==8.4.1`.
- NO heredocs anywhere in the Dockerfile (no `RUN cat <<EOF`, no `COPY <<EOF`): the legacy builder does not support them.
  Put every file in `environment/` and `COPY` it. Generate larger or randomized data at build time with a script you COPY and
  RUN (fixed random seed, deterministic), then delete the generator if it would reveal answers.
- No `ADD <url>`, no curl/wget/git clone/npm install/go get/cargo fetch of anything remote, no `VOLUME`, no `USER` other than root
  at the end, no ENTRYPOINT/CMD that matters (the container is started with `sleep`; nothing auto-starts, no systemd).
- The Docker build context is the `environment/` folder itself, so COPY sources are relative to it: write
  `COPY app/ /app/` or `COPY gen_data.py /tmp/gen_data.py` (NEVER `COPY environment/...`). Every file you COPY must be
  provided as its own `===FILE: environment/...===` block.
- Never COPY `tests/` or `solution/` into the image. Set `WORKDIR /app` (or another explicit dir).
- Use `ENV DEBIAN_FRONTEND=noninteractive` before apt-get. On python:* images do not apt-install python3/python3-pip/python3-dev
  (python is already there); on ubuntu:24.04 pip needs `--break-system-packages`.
- The agent's container also has NO network. Everything the agent needs (compilers, libraries, docs) must be in the image.
- Containers get 2 CPUs and 4 GB RAM. solve.sh and the tests must each finish well within 10 minutes (aim < 2 min).

### Quality rules (a strict reviewer checks every one)
0. instruction.md is the final, clean task statement addressed to the agent: no deliberation, no self-corrections, no
   alternative designs, no notes about the tests or the reference solution, no TODOs. State each requirement once.
1. The instruction states EVERYTHING the tests check: exact paths, file names, output formats (column order, separators,
   headers, number formatting/rounding, sorting, trailing newline rules), CLI arguments, exit codes, error handling, and
   every edge-case rule the hidden tests exercise. Nothing tested may be left implicit or "obvious".
2. Nothing in the instruction (including any examples) contradicts the tests. Hand-check every example you give.
3. The tests check what the instruction asks for — behaviour/content, not mere file existence. A test that would pass when the
   named files merely exist (containing "0") is a defect.
4. No obvious shortcut: the expected answers must not be visible in the environment; tests should exercise behaviour on
   inputs the agent has not seen (generate fresh inputs inside the test, or keep hidden fixtures under tests/) and compare
   against expectations computed independently inside the tests (e.g. a small reference implementation in the test file).
5. solve.sh computes the result (writes and runs a real program/config/fix); it must never just echo precomputed answers.
   solve.sh must not read anything from /tests.
6. Deterministic: no dependence on wall-clock time, randomness without fixed seeds, network, or ordering of unordered things
   unless the instruction specifies the order. Tests must be re-runnable (running them twice gives the same result; do not
   delete or mutate the agent's outputs or inputs in a way that changes a second run).
7. The untouched starting environment must FAIL the tests, and the reference solution must PASS them every time.
8. Python dependencies are pinned. Every output file and data format is named exactly in the instruction.
9. The tests must be robust to harmless variation that the instruction allows (e.g. if the instruction does not fix key order
   in JSON, parse the JSON instead of comparing text).
10. If a service must be running at test time (web server, database, ...), say so explicitly in the instruction (e.g. "leave
    nginx running on port 8080"), or have the tests start it themselves from the agent's config files.

### Difficulty target
The task is for training strong AI coding agents, so it must be genuinely challenging: a skilled engineer would need
30-120 minutes. Good sources of difficulty: many precisely specified rules that interact; subtle edge cases (all stated in
the instruction) that hidden tests exercise; needing to explore and understand an existing codebase/data/config in the
container; several distinct bugs to find; multi-stage pipelines where one slip breaks the result; exact numeric results.
Bad sources of difficulty (forbidden): vague or missing requirements, guessing hidden conventions, contradictions, flaky
timing, huge outputs, tasks that require internet.
The task must be original: do not reproduce known benchmark tasks (Terminal-Bench, SWE-bench, etc.).

## Output format
Output each file as a block, exactly like this (no other text between blocks; no markdown code fences around files):

===FILE: instruction.md===
<content>
===FILE: environment/Dockerfile===
<content>
===FILE: environment/<other files...>===
<content>
===FILE: solution/solve.sh===
<content>
===FILE: tests/test_outputs.py===
<content>
===END===

Files are written verbatim. Keep the whole task folder small (< 300 KB total, < 40 files); generate big data at build time.
"""

SYSTEM_GEN = ("You are an expert creator of realistic, rigorous, self-verifying terminal tasks (Harbor format) used to "
              "train and evaluate AI agents working in Linux containers. You write complete, working files: the "
              "reference solution must pass the tests and the starting state must fail them.")

def gen_prompt(idea: dict) -> str:
    return (f"Create one complete Harbor task implementing this idea.\n\n"
            f"Category: {idea['category']}\nTitle: {idea['title']}\nIdea: {idea['summary']}\n\n"
            f"You may adapt details to make the task fully specified, verifiable offline, and challenging.\n"
            + FORMAT_SPEC +
            "\nBefore writing files, think through: the exact spec, the hidden test cases, how the tests compute expected "
            "results independently, and verify your solution against each test mentally. Then output the files.")

BRAINSTORM = """You are designing a large, diverse curriculum of challenging terminal tasks for AI agents working in an
offline Linux (Debian/Ubuntu) Docker container with root access. Each task must be verifiable by automated tests after the
agent finishes (checking files, program behaviour on hidden inputs, running services, databases, etc.).

Category: {category}
Flavour hint (use it loosely for variety): {flavour}

Propose {n} distinct, original task ideas in this category. Each must be:
- realistic work an engineer might do (software engineering, data processing, sysadmin, debugging, ...);
- hard: needs 30-120 minutes for a skilled engineer, with many precise, interacting requirements or several subtle bugs;
- fully specifiable in a written instruction (no guessing) and checkable deterministically offline;
- solvable using only: Python 3.12 + common pinned pip packages, standard Debian packages (gcc, make, cmake, git, sqlite3,
  postgresql, mariadb, redis, nginx, apache2, haproxy, jq, awk, openssl, ffmpeg, imagemagick, pandoc, gdb, strace, node,
  go, rust, java, ruby, perl, php, lua, tcl, R, gfortran, ...). No internet, no GPUs, no GUIs, no systemd.
- different from each other in core problem (not the same problem with different file formats or names).
Avoid overused clichés (plain "parse an Apache log and count status codes", "fix a typo", "todo app", "hello world").

Output a JSON list only, no prose: [{{"title": "...", "summary": "3-5 sentences: the concrete setup in the container, what the agent must produce or fix, and what the tests will verify"}}, ...]"""

CATEGORIES = [
 ("Implement a command-line text-processing tool from a precise spec", ["unix filters", "report formatting", "column alignment", "templating"]),
 ("Log analysis and incident reconstruction", ["web servers", "auth logs", "distributed traces", "application logs with multiline stack traces"]),
 ("CSV/TSV data cleaning, deduplication and reconciliation", ["finance", "retail inventory", "HR records", "sensor data"]),
 ("JSON/YAML/TOML/XML transformation and validation", ["config migration", "API payloads", "schema evolution", "manifests"]),
 ("SQL with SQLite: complex queries, views, triggers, migrations", ["window functions", "recursive CTEs", "data repair", "reporting"]),
 ("PostgreSQL or MariaDB administration and querying (server started inside the container)", ["roles and grants", "schema migration", "query tuning", "backup/restore"]),
 ("Debug a Python package with several subtle bugs (spec + failing behaviour given)", ["parsers", "numerical code", "caching", "date handling"]),
 ("Debug a C program built with make (logic and memory bugs)", ["data structures", "file formats", "string handling", "bit manipulation"]),
 ("Debug or extend a Go program", ["CLI tools", "concurrency", "HTTP handlers tested locally", "encoding"]),
 ("Debug or extend a Rust program (offline, std-only or vendored crates)", ["parsers", "state machines", "algorithms", "iterators"]),
 ("Debug or extend a Node.js program (no npm downloads, built-in modules only)", ["streams", "event processing", "CLI", "data transforms"]),
 ("Fix a broken build system (Make/CMake/autotools) for a multi-file project", ["static/shared libraries", "generated sources", "install targets", "cross-directory builds"]),
 ("Git repository forensics and history surgery", ["recover lost work", "rewrite history", "bisect a regression", "merge conflicts"]),
 ("Robust bash scripting with tricky edge cases", ["file names with spaces/newlines", "locking", "argument parsing", "atomic updates"]),
 ("Linux users, groups, permissions, ACLs and sudoers", ["shared directories", "service accounts", "umask/setgid", "audit and fix"]),
 ("nginx configuration (tested by running nginx and making local requests)", ["routing and rewrites", "caching headers", "auth", "virtual hosts"]),
 ("HAProxy/lighttpd/apache2 configuration tested locally", ["load balancing", "ACLs", "header manipulation", "TLS with self-signed certs"]),
 ("Implement a small interpreter, assembler or virtual machine", ["stack machines", "expression languages", "query languages", "macro processors"]),
 ("Parse and produce a binary file format", ["custom container formats", "checksummed records", "bit-packed data", "endianness"]),
 ("Archives and compression (tar, zip, gzip, zstd, xz) handling", ["incremental backups", "repairing archives", "deterministic packing", "manifest verification"]),
 ("Cryptography and PKI with openssl (offline)", ["certificate chains", "signing and verification", "key rotation", "encrypted data recovery"]),
 ("Algorithms on graphs and scheduling", ["dependency resolution", "routing", "resource allocation", "critical path"]),
 ("Discrete-event or business-rule simulation with exact outputs", ["banking ledgers", "inventory", "queues", "elevators/traffic"]),
 ("Numerical computing with numpy/scipy and exact tolerances", ["interpolation", "linear algebra", "signal processing", "statistics"]),
 ("Date, time, timezone and calendar logic", ["DST transitions", "business days and holidays", "recurring events", "time series resampling"]),
 ("Text encodings, Unicode normalization and mojibake repair", ["legacy encodings", "BOMs", "grapheme widths", "transliteration"]),
 ("Performance optimization of a slow program while keeping exact output", ["algorithmic complexity", "I/O batching", "SQL indexing", "caching"]),
 ("Process management, job runners and concurrency", ["dependency-aware parallel execution", "retries and timeouts", "file locking", "signals"]),
 ("Redis or memcached data tasks (server run locally)", ["data migration", "rate limiting", "leaderboards", "key expiry audits"]),
 ("Configuration generation from inventories and templates", ["INI/TOML merging with precedence", "env overlays", "secrets redaction", "validation"]),
 ("Package/version constraint resolution and lockfiles", ["semver ranges", "conflict reporting", "upgrade planning", "dependency trees"]),
 ("Static analysis and source code transformation (AST-based)", ["Python refactoring", "dead code detection", "import graphs", "code metrics"]),
 ("Build an HTTP API service tested with local requests", ["REST semantics", "pagination", "validation errors", "idempotency keys"]),
 ("Implement a network protocol server/client over TCP/UDP on localhost", ["line protocols", "binary framing", "key-value stores", "pub/sub"]),
 ("Image processing with ImageMagick or Pillow with checkable results", ["thumbnails and metadata", "pixel statistics", "sprite sheets", "format conversion"]),
 ("Audio/video processing with ffmpeg or sox (generated media)", ["segmenting", "metadata", "concatenation", "silence detection"]),
 ("Document processing: PDF, Markdown, HTML, DOCX conversion and extraction", ["tables", "tables of contents", "link checking", "templated reports"]),
 ("Spreadsheet automation with openpyxl", ["formulas", "multi-sheet consolidation", "formatting rules", "pivot-like summaries"]),
 ("Security auditing and hardening of a container", ["leaked secrets", "insecure permissions", "vulnerable configs", "suspicious processes/cron"]),
 ("Diff, patch and merge tooling", ["three-way merge", "patch application with fuzz", "structured diffs", "changelogs"]),
 ("Data validation and schema enforcement", ["JSON Schema", "referential integrity", "custom validators", "error reports"]),
 ("Geospatial and geometric computation", ["polygons and point-in-polygon", "distances", "routing on grids", "coordinate transforms"]),
 ("Financial and accounting calculations with exact rounding rules", ["amortization", "currency conversion", "tax rules", "invoice reconciliation"]),
 ("Bioinformatics sequence file processing", ["FASTA/FASTQ", "k-mers", "alignments", "variant files"]),
 ("Polyglot scripting: Perl, Ruby, PHP, Lua or Tcl tasks", ["legacy script repair", "porting", "text munging", "small services"]),
 ("Java (javac only, no Maven downloads) program debugging or implementation", ["collections", "parsing", "concurrency", "file processing"]),
 ("Scheduling and cron expression handling", ["next-run computation", "crontab audits", "job calendars", "overlap detection"]),
 ("Message queue and pub/sub with mosquitto (MQTT) on localhost", ["topic routing", "retained messages", "bridging data to files", "QoS behaviour"]),
 ("Filesystem and disk image tasks (loop-free: mtools, e2fsprogs tools on image files, squashfs)", ["FAT images", "ext4 image inspection", "file recovery", "image building"]),
 ("Data pipeline / ETL with dependency-ordered stages", ["incremental processing", "late-arriving data", "checkpointing", "idempotent loads"]),
 ("Machine-learning-free statistics and analytics with exact expected outputs", ["A/B test analysis", "cohort retention", "funnel metrics", "anomaly flags"]),
 ("Debugging with gdb/strace/ltrace/valgrind to find root causes", ["crashing binaries", "hanging processes", "wrong config lookup paths", "leaks"]),
 ("Email and DNS data: zone files, mbox/maildir, headers", ["zone validation", "mailbox splitting", "header parsing", "SPF/DKIM-like records"]),
 ("Template engines and code generation", ["generating code from schemas", "protobuf/grpc tooling", "SQL generation", "docs generation"]),
 ("Search and indexing: build an inverted index or query engine", ["ranking rules", "tokenization", "phrase queries", "incremental updates"]),
 ("Caching, rate limiting and consistency algorithms implemented as libraries", ["LRU/LFU", "token buckets", "consistent hashing", "write-back caches"]),
 ("State machines and workflow engines", ["order lifecycles", "approval flows", "protocol states", "retry policies"]),
 ("Text-based game or puzzle solvers with exact outputs", ["grid puzzles", "constraint satisfaction", "board evaluation", "pathfinding"]),
 ("R or Fortran legacy numerical/statistical code tasks", ["porting", "fixing numerical bugs", "reproducing reports", "file I/O"]),
 ("Monitoring and metrics: Prometheus-style exposition, aggregation, alert rules", ["histogram math", "rate calculations", "alert evaluation", "label rewriting"]),
]

FLAVOURS = ["healthcare clinic", "airline operations", "e-commerce", "university registrar", "logistics/shipping", "game studio",
            "public transit", "energy grid", "manufacturing plant", "newsroom", "biotech lab", "library system",
            "hotel bookings", "telecom billing", "insurance claims", "space mission telemetry", "music streaming",
            "agriculture sensors", "legal documents", "municipal government", "weather station network", "stock exchange",
            "restaurant chain", "car rental", "open-source project infrastructure", "cybersecurity SOC", "IoT fleet",
            "payroll", "elections office", "museum archive", "sports league", "shipping port", "ride sharing", "school district"]
