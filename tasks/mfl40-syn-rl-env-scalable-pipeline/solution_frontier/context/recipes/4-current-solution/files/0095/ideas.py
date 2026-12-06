import asyncio, json, re, sys, random
from common import *

AREAS = [
 "text-processing CLI tools implementing a precise spec (formatters, column aligners, wrappers, report generators, diff-like tools)",
 "parsers and converters for configuration/data formats (INI/TOML-like dialects, CSV dialects, custom DSLs, fixed-width records) with strict error handling",
 "interpreters and evaluators for small languages (expression evaluators, stack machines, template engines, rule engines, macro processors)",
 "custom binary file formats: parsing, validating and producing them (headers, endianness, varints, checksums, alignment, nested chunks)",
 "compression and encoding codecs implemented from a written spec (RLE/LZ/Huffman variants, base-N alphabets, bit packing, delta encoding)",
 "scheduling and calendar computations (cron-like expressions, recurrence rules, business-day calendars, time zones and DST, shift rosters)",
 "dependency resolution and version-constraint solving (semver ranges, lockfile generation, topological build ordering, conflict reporting)",
 "protocol and state-machine implementations (wire-protocol framing, stream reassembly, retransmission simulators, session state tracking)",
 "local network services with exact behaviour (HTTP/TCP/unix-socket servers that must be left running; request routing, auth, pagination, idempotency, rate limits)",
 "SQLite database work (schema migrations preserving data, complex report queries, repairing inconsistent data, triggers, recursive CTEs)",
 "git repository surgery (history rewriting, recovering lost commits, conflict resolution by stated rules, bisecting regressions, hooks, submodule-free monorepo splits)",
 "C programming: implement or repair C programs and libraries (memory bugs, undefined behaviour, parsers, data structures) built with gcc/make",
 "Go programs using only the standard library: implement or repair CLI tools, concurrency bugs, encoders",
 "Rust programs using only the standard library: implement or repair CLI tools and libraries",
 "Node.js programs using only built-in modules: implement or repair CLI tools, streams, async bugs",
 "robust bash scripting and POSIX pipelines (awk/sed/sort/join) for hostile inputs: odd filenames, quoting, locale, large files",
 "build systems: fixing Makefile/CMake/autotools projects, static vs shared linking, symbol visibility, cross-language FFI (ctypes/cffi), incremental build correctness",
 "Python packaging and project repair: broken packages, entry points, plugin discovery, import cycles, namespace packages, version pin conflicts (offline)",
 "debugging Python codebases with several subtle interacting bugs (off-by-one, aliasing/mutation, float precision, timezone, encoding, caching)",
 "performance optimisation: a correct but far-too-slow program must become fast enough (algorithmic change) while producing identical output",
 "concurrency: fixing data races, deadlocks, lost wakeups and ordering bugs in threaded/async/multiprocess code under a stress harness",
 "log analysis and incident forensics: reconstructing timelines, sessionisation, correlation across services, exact anomaly rules",
 "data cleaning and ETL across CSV/JSON/XML/SQLite with messy inputs: deduplication, reconciliation, schema drift, unit normalisation",
 "numerical and scientific computing: numerical methods to a stated tolerance, statistics by exact definitions, signal processing, interpolation",
 "graph algorithms on realistic data files (dependency graphs, routing with constraints, cycles, dominators, flows, critical paths)",
 "combinatorial optimisation and constraint solving with a verifiable optimum (scheduling, packing, assignment, cutting, routing)",
 "financial and ledger computations (double-entry reconciliation, amortisation schedules, FIFO/LIFO tax lots, multi-currency rounding, invoicing rules)",
 "geometry and geospatial computations (polygon operations, great-circle math, tile/grid indexing, coordinate transforms, interval/rectangle unions)",
 "bioinformatics-style sequence processing by an exact spec (FASTA/FASTQ/SAM-like parsing, alignment scoring, k-mers, variant calling rules)",
 "Linux system administration: users, groups, permissions, ACLs, sudoers, umask and setgid policies - auditing and remediation scripts",
 "web server configuration (nginx/apache/haproxy/lighttpd): routing, rewrites, headers, caching, virtual hosts, upstream failover; server must run",
 "TLS and crypto operations with openssl: private CA chains, certificates with exact fields/extensions, signing/verification, encrypted file formats",
 "service configuration and repair: sshd, cron, logrotate, supervisor, rsyslog-less logging pipelines, environment/profile setups",
 "PostgreSQL or MariaDB administration: roles and privileges, restoring broken dumps, fixing configuration, query tuning with indexes, migrations",
 "Redis/memcached/MQTT (mosquitto) setups and clients with specific behaviours: persistence, ACLs, pub/sub bridges, cache invalidation tools",
 "filesystem forensics and recovery: corrupted or nested archives, disk images handled without mounting (mtools/debugfs/squashfs tools), file carving, timestamps",
 "application security: find and patch vulnerabilities (injection, traversal, deserialisation, weak auth) in a small app while preserving behaviour",
 "reverse engineering: understand an obfuscated script or stripped compiled binary and re-implement or invert its algorithm",
 "emulators and virtual machines: implement a CPU/bytecode VM, assembler or disassembler from a written spec to run provided programs",
 "document and media processing with exact outputs (PDF manipulation with qpdf/poppler, image transforms with ImageMagick/Pillow, audio with sox/ffmpeg, graphviz)",
 "data serialisation and schemas (protobuf wire format by hand, msgpack/CBOR-like encoders, schema evolution and compatibility checkers)",
 "porting and migration: port a legacy script (Perl, PHP, bash, awk, Ruby, Lua) to another language with bit-identical behaviour incl. quirks",
 "test engineering: write a test suite that must pass on a correct implementation and detect each of several hidden buggy variants (mutants)",
 "API clients against a provided local mock server: pagination, retries with backoff, rate limits, ETags, partial failures, idempotent sync",
 "text encodings and Unicode: mixed-encoding repair, normalisation, grapheme/width-aware formatting, locale-independent collation by stated rules",
 "discrete-event simulations by exact rules (elevators, CPU schedulers, cache hierarchies, memory allocators, network queues, inventory)",
 "compilers and code transformation: minifiers, linters with exact rule sets, AST rewrites, constant folding, pretty-printers, small transpilers",
 "monitoring and metrics: SLO/error-budget reports, percentile latencies by exact definitions, alert-rule evaluation over time-series, histogram merging",
 "infrastructure config generation and validation (Kubernetes-like manifests, CI pipelines, compose files, Terraform-like plans) by explicit rule sets",
 "email processing: MIME/mbox parsing, header decoding, threading algorithms, bounce classification, local postfix/dovecot delivery setups",
 "spreadsheets and office documents: XLSX/DOCX/CSV extraction, formula evaluation, pivot-style reports, template filling (openpyxl, python-docx)",
 "polyglot repairs or implementations in Java, Ruby, Perl, PHP, Lua, R or Fortran using only their standard libraries",
 "classical cryptography and checksums by spec: custom ciphers, CRC variants, hash constructions, key recovery under stated constraints",
 "data-structure implementations with exact trace outputs (LRU/LFU/ARC caches, B-trees, tries, interval trees, skip lists, bloom filters, ropes)",
 "query engines: mini SQL, JSONPath/XPath-like selectors, log query languages, or filter-expression evaluators over files",
 "diff, patch and merge tooling: unified diff generation, patch application with offsets/fuzz, three-way merge, structural JSON/YAML diff",
 "network data analysis offline: pcap parsing, netflow aggregation, CIDR/subnet math, longest-prefix routing, firewall-rule evaluation simulators",
 "workflow and job orchestration: Makefile-like DAG executors, retry/backoff and timeout semantics, cron-like runners, resumable pipelines",
 "process and OS interfaces: /proc parsing, resource accounting, signal handling daemons, zombie reaping, file locking, pipes and ptys",
 "inventory, logistics and booking domain logic: reservation conflicts, stock allocation, pricing rules engines, tariff/tax computation with precedence",
 "scientific data files: NetCDF/HDF5/FITS-like or columnar files, unit conversion, resampling, gap filling, QC flagging by exact rules",
 "access-control and policy engines: RBAC/ABAC evaluation, IAM-like policy simulation with deny precedence, path-based ACL inheritance",
 "version-control-like tools built from scratch: content-addressed stores, snapshot/restore, delta chains, merge-base, garbage collection",
 "string algorithms and search: tokenisers, fuzzy matching by exact metrics, inverted indexes with ranking, glob/regex engines, autocomplete",
 "time-series processing: resampling with irregular timestamps, gap/outlier rules, rolling windows with exact boundary semantics, downsampling",
 "legacy data formats and migration: COBOL-style copybooks, EBCDIC, packed decimals, mainframe fixed records, old date encodings",
 "template/config management: layered config merging with precedence, variable interpolation with cycles detection, secrets redaction, env overrides",
 "games and puzzles engines by exact rules: move generators, solvers with required optimal answers, rule validators, replay verifiers",
 "resource accounting and billing: usage metering with tiered pricing, proration, overlapping reservations, credits and rounding policies",
 "debugging compiled programs with gdb/valgrind/strace: find and fix crashes, leaks, wrong output in C/C++ projects with multiple translation units",
]

PROMPT = """You design benchmark tasks for terminal-using AI coding agents. Propose {n} DISTINCT, original task ideas in this area:

AREA: {area}

Context: each task runs in a Linux container with no network. The agent gets a written instruction and a root bash shell (at most 100 commands) and must produce a deliverable that hidden automated tests then verify strictly (binary pass/fail).
The tasks must be HARD for a strong coding agent (it should fail more often than it succeeds) yet completely FAIR (the instruction will state every rule that the tests check). Good difficulty comes from intricate, precisely specifiable work: many interacting rules and edge cases, non-obvious algorithms, multi-step debugging of a realistic system with several independent faults, strict output formats, hidden test inputs that differ from visible examples, performance limits. Bad difficulty: vagueness, trivia, guessing, needing internet, GPUs or large compute.

Feasibility constraints:
- Offline. Available software: Debian/Ubuntu apt packages (gcc/g++/make/cmake, go, rustc/cargo, node, java, perl, ruby, php, lua, R, gfortran, nginx, apache2, haproxy, lighttpd, redis, memcached, mosquitto, postgresql, mariadb, sqlite3, openssh, git, cron, supervisor, logrotate, openssl, imagemagick, ffmpeg, sox, graphviz, pandoc, poppler-utils, qpdf, tcpdump, gdb, valgrind, strace, jq, squashfs-tools, mtools, e2fsprogs...) and common Python wheels (numpy, pandas, scipy, pyyaml, requests, flask, fastapi, sqlalchemy, lxml, pillow, openpyxl, networkx, cryptography, ortools, pytest ...). Go/Rust/Node/Java code may only use the standard library (nothing can be downloaded).
- No systemd, no docker, no kernel modules, no mounting, no privileged networking. Services run as plain background processes on localhost.
- The whole package (environment files, reference solution, hidden tests) must be writable in roughly 600 lines; bulk input data is produced by a small deterministic generator script.
- Verification must be automatic, deterministic and strict; it must not depend on wall-clock time, randomness or the network.
- Do not reproduce tasks from public benchmarks or textbooks (no FizzBuzz, word-count, plain LRU, generic "parse nginx log", Game of Life, sudoku etc.); invent a specific realistic scenario with its own rules.

Return ONLY a JSON array of {n} objects with these keys:
 "slug": unique short-kebab-case name, 3-5 words, specific to the idea
 "title": one line
 "scenario": 2-3 sentences - the realistic situation and what the container initially contains
 "deliverable": exactly what the agent must produce (a program at a path, a fixed project, a running service, result files...)
 "rules": 7-10 short strings, each naming one specific tricky rule or edge case that makes the task hard and that the tests will check
 "verification": 1-2 sentences on how hidden tests verify the deliverable (e.g. run it on fresh generated inputs and compare with a reference implementation kept in the tests)
 "base": one of "python:3.12-slim-bookworm", "ubuntu:24.04", "debian:bookworm-slim", "node:22-bookworm-slim", "golang:1.23-bookworm", "rust:1.83-slim-bookworm"
The {n} ideas must differ in their core problem (not the same problem with other names or formats)."""

async def one(i, area, n):
    for attempt in range(3):
        content, fin, _ = await chat([{"role": "user", "content": PROMPT.format(n=n, area=area)}], max_tokens=12000, effort="low", temperature=0.9, tag="ideas")
        if not content:
            continue
        m = re.search(r"\[.*\]", content, re.S)
        if not m:
            continue
        try:
            arr = json.loads(m.group(0))
        except Exception:
            continue
        out = []
        for a in arr:
            if isinstance(a, dict) and a.get("slug") and a.get("rules"):
                a["area_idx"] = i
                a["area"] = area
                out.append(a)
        if out:
            return out
    return []

async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    outp = sys.argv[2] if len(sys.argv) > 2 else "ideas.jsonl"
    res = await asyncio.gather(*[one(i, a, n) for i, a in enumerate(AREAS)])
    seen = set()
    k = 0
    with open(outp, "w") as f:
        for arr in res:
            for a in arr:
                slug = re.sub(r"[^a-z0-9-]", "", a["slug"].lower().replace("_", "-").replace(" ", "-"))[:48].strip("-")
                if not slug or slug in seen:
                    continue
                seen.add(slug)
                a["slug"] = slug
                f.write(json.dumps(a) + "\n")
                k += 1
    print("ideas", k, "areas", len(AREAS))
    s = await session(); await s.close()

asyncio.run(main())
