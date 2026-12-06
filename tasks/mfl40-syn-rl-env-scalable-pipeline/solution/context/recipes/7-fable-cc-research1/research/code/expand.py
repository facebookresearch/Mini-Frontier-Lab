import concurrent.futures as F, re, json, sys, random
from pathlib import Path
from api import chat, ROOT
R2=Path("/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge")
dom=[]
for f in ("domains","domains2","domains3"):
    for l in (R2/f).read_text().splitlines():
        if l.count("|")>=2:
            s,tag,d=l.split("|",2); dom.append((s,d))
AREAS="""log-forensics|Server and application log processing for operators: multi-line stack trace reassembly, rotated/compressed segment ordering, clock-skew correction between hosts, session reconstruction, rate/burst detection with sliding windows, structured field extraction with quoting rules
config-formats|Configuration file tooling: nginx-style block configs with includes and inheritance, systemd unit drop-in merging, INI interpolation, sshd Match blocks, sudoers alias expansion, HAProxy ACL evaluation, logrotate policy simulation, crontab schedule expansion with DST
package-versions|Package and dependency maintenance: Debian version comparison and dependency/conflict resolution, RPM EVR ordering, semver range intersection, lockfile minimal upgrade planning, pip-style marker evaluation, virtual packages and provides/replaces, autoremove reachability
archive-formats|Archive and container formats: tar pax/GNU long names and sparse maps, zip central directory repair and zip64, cpio newc hardlinks, ar symbol tables, squashfs-like fragment tables, incremental backup chains with renames and deletions
filesystem-images|Filesystem images and layouts: FAT12/16 cluster chains and long filenames, ext2-like block groups and indirect blocks, ISO9660 path tables, journaling replay, inode link-count audit, quota accounting with hard links, overlay/whiteout layer resolution
network-config|Network administration artifacts: longest-prefix routing with policy rules, iptables/nftables ruleset evaluation with chains and jumps, DHCP lease pool reconciliation, DNS zone file expansion with $ORIGIN/$TTL/$GENERATE and delegation, VLAN/bridge reachability, CIDR aggregation with exclusions
text-toolchain|Text tool reimplementation with exact semantics: sed-like address ranges and hold space, awk-like field splitting, printf formatting, sort -k key specs with locale-free rules, join/comm semantics, diff3 merges, column alignment with wide characters, shell quoting/brace/glob expansion
build-systems|Build and CI tooling: Makefile variable flavors and pattern rule resolution, ninja depfile/deps logs and dirty propagation, compile_commands transformations, incremental rebuild planning with content hashes, CI matrix include/exclude expansion, artifact cache key derivation
vcs-internals|Version control internals on local data: three-way merge with rename detection, rebase todo-list simulation, packfile/delta reconstruction, commit-graph reachability and merge bases, blame through moves, sparse-checkout cone matching, gitignore/gitattributes precedence, patch application with fuzz and offsets
binary-inspection|Executable and binary formats: ELF section/segment/symbol/relocation processing, DWARF-like unwinding tables, PE import tables, Mach-O load commands, bytecode disassembly with jump targets, core-dump note parsing, endian-aware struct layout and padding rules
data-wrangling|Tabular data processing: CSV dialect sniffing and RFC4180 edge cases, slowly changing dimension merges, as-of joins, window functions with ties and frames, pivot/unpivot with sparse keys, deduplication with survivorship rules, unit-aware schema evolution, late-arriving corrections
time-calendar|Time and scheduling computations: recurring event expansion with exceptions (RRULE subset), business-day calendars and settlement dates, timezone transitions with folds/gaps, leap seconds tables, shift roster constraints, SLA clocks with pauses, ISO week numbering
storage-engines|Storage engine mechanics: write-ahead log replay with checkpoints and torn records, B-tree page splits/merges, LSM compaction with tombstones and snapshots, MVCC visibility, buddy/slab allocators, extent maps with copy-on-write, bloom/cuckoo filter serialization
distributed-traces|Distributed systems artifacts processed offline: vector clock causality checks, Raft log matching and commit index, CRDT merges (OR-set, RGA, LWW with ties), two-phase commit recovery from logs, gossip membership convergence, consistent hashing rebalancing with virtual nodes, linearizability check on small histories
parsers-interpreters|Language tooling: expression parsers with precedence/associativity and error recovery, macro expansion with hygiene-free rules, template engines with scopes and filters, bytecode VMs with call frames, register allocation, type inference for a tiny language, regex engine with capture semantics, pretty-printers with line-breaking
encoding-serialization|Wire and serialization formats: protobuf wire decoding with packed/unknown fields, CBOR/MessagePack canonical forms, ASN.1 DER TLV with long lengths, varint/zigzag streams, bencode, base32/base85 variants with padding, UTF-8/UTF-16 surrogate repair, quoted-printable and MIME multipart boundaries
monitoring-metrics|Monitoring and metrics pipelines: Prometheus-style counter resets and rate/increase extrapolation, histogram quantile interpolation, downsampling with staleness markers, alert rule state machines with for/keep-firing, SLO burn-rate windows, cardinality accounting with label matchers
access-control|Access control evaluation: POSIX ACL mask and default inheritance, RBAC with role hierarchies and deny overrides, IAM-like policy documents with wildcards and conditions, Unix permission checks along path traversal with sticky/setgid, capability bounding, file ownership remapping across uid ranges
process-scheduling|Operating system simulation from traces: CPU schedulers (MLFQ, CFS-like vruntime, EDF) with preemption and priority inheritance, page replacement with dirty/reference bits, cgroup hierarchical quota throttling, OOM scoring, deadlock detection in lock traces, timer wheel cascades
compression-codecs|Compression and coding: canonical Huffman with length limits, LZ77/LZSS window semantics, run-length variants in image formats, arithmetic/range coder state, delta/zigzag column codecs, dictionary coding with resets, bit-packing with frame-of-reference, checksum combinations (CRC, Adler, Fletcher)
media-formats|Media container and raster formats: PNG chunk/filter reconstruction and interlacing, BMP/TGA/PNM variants, WAV/AIFF chunk parsing and resampling of integer PCM, GIF LZW frames and disposal, subtitle timing retiming (SRT/VTT/ASS), ID3-like tag frames, palette quantization with canonical ties
geo-spatial|Geospatial processing with exact arithmetic: polygon clipping and winding rules, tile pyramid indexing, quadkey/geohash neighbors, line simplification with topology preservation, GPS track segmentation and stop detection, grid coordinate conversions with integer math, map-matching on small road graphs
finance-ledgers|Finance and accounting operations: double-entry posting with multi-currency rounding, FIFO/LIFO/average lot matching with wash rules, amortization schedules with day-count conventions, invoice proration and tax rounding allocation, bank reconciliation with fuzzy-free matching rules, chargeback state machines
inventory-logistics|Logistics and inventory planning with exact rules: bill-of-materials explosion with substitutes and yields, bin/slot allocation with constraints, route manifests with time windows, batch/expiry FEFO picking, container load sequencing, reorder-point simulation with lead times and backorders
api-protocol-traces|Protocol traces processed offline: HTTP/1.1 message framing with chunked/trailers/pipelining, HTTP caching freshness and validators, cookie jar matching rules, OAuth-less token bucket rate limiter replay, WebSocket frame fragmentation, SMTP dialogue state machine, TLS-free record reassembly from segments
document-markup|Document and markup processing: Markdown subset to canonical AST with nesting rules, reStructuredText tables, HTML tree construction for a strict subset, table of contents numbering and cross-reference resolution, citation formatting, line-breaking/justification, footnote placement, diff of structured documents
scientific-data|Scientific data handling with exact outputs: unit conversion with dimension checking, significant-figure rounding rules, sparse matrix format conversions (CSR/CSC/COO) with duplicates, interval arithmetic, rational linear algebra, peak detection with prominence, calibration curve piecewise inversion
testing-ci-reports|Test and CI report tooling: JUnit/TAP merging with retries and flaky classification, coverage (lcov-like) merging with branch data and line remapping after edits, benchmark regression detection with noise rules, test sharding/balancing with historical timings, bisect simulation over a commit DAG
shell-sessions|Shell and terminal semantics: POSIX shell word expansion order, here-doc and quoting rules, job-control state from event logs, PATH/alias/function resolution, environment inheritance across subshell trees, readline-style editing command replay, terminal escape sequence screen rendering
database-admin|Database administration offline: query plan cost comparison for a toy optimizer, index selection given predicates, transaction schedule serializability and lock-wait graphs, logical replication slot/LSN bookkeeping, vacuum/bloat estimation, schema migration ordering with dependencies, foreign-key cascade simulation
security-hygiene|Defensive security hygiene on local files (no attack tooling): certificate chain/validity window reasoning over JSON-described certs, password policy auditing, secrets redaction with overlapping patterns, file integrity baseline diffs, audit log correlation, permission drift reports, SBOM license/compatibility resolution
cloud-infra|Infrastructure-as-code reasoning offline: resource dependency graphs and plan ordering with create-before-destroy, autoscaling policy simulation with cooldowns, load balancer weighted/least-connection replay, quota/billing tier computation, rolling update with maxSurge/maxUnavailable and readiness gates, subnet allocation
message-queues|Messaging systems replay: consumer-group partition assignment and rebalancing (range/sticky), offset commit and redelivery semantics, dead-letter routing with retry backoff schedules, exactly-once dedup windows, priority queues with aging, topic compaction with tombstones, AMQP-like routing keys and bindings
caching-layers|Cache behaviour simulation: LRU/LFU/ARC/2Q/Clock eviction with exact tie rules, TTL and stale-while-revalidate, write-through/write-back with dirty flush ordering, multi-tier promotion/demotion, cache stampede locks, size-aware eviction (GDSF), negative caching
graph-ops|Graph processing for operations data: dependency cycle reporting with canonical cycles, dominator trees, critical path with calendars, minimum cut reports on small capacity graphs, strongly connected component condensation ordering, incremental transitive reduction, shortest paths with turn restrictions
string-algorithms|Text algorithms in practical tools: fuzzy matching with custom edit costs and transpositions, suffix-array based repeated region reports, tokenization with Unicode-category-free explicit rules, stemming with rule tables, spell-suggest ranking, wildcard/glob pattern set matching, line-ending and whitespace normalization policies
numeric-fixed-point|Exact numeric tooling: arbitrary-precision decimal formatting and rounding modes, fixed-point DSP filters with saturation, checksum/ISBN/IBAN-like validators with correction, big rational continued fractions, base conversion with repeating expansions, calendar/epoch integer math, bankers rounding allocation
game-simulation|Deterministic simulations and rule engines: cellular automata with boundary rules, tile-based pathfinding with costs and doors/keys, card/board game rule adjudication, physics-free elevator/traffic controllers, tournament bracket/seeding and tie-break tables, inventory crafting dependency resolution
embedded-firmware|Embedded/firmware data handling offline: Intel HEX/S-record merging with overlaps and gaps, flash wear-leveling log replay, bootloader slot selection with rollback counters, CAN/DBC signal extraction with multiplexing, register map bitfield codecs, EEPROM circular config records with CRC
email-calendaring|Mail and calendaring data: mbox/Maildir parsing with From-escaping, RFC 2047 encoded words and header folding, thread reconstruction (References/In-Reply-To), iCalendar expansion with EXDATE/RECURRENCE-ID, vCard merging, sieve-like filter rule evaluation, bounce classification
workflow-orchestration|Workflow/orchestration engines replayed offline: DAG task scheduling with retries, pools and priorities, cron catch-up/backfill semantics, saga compensation ordering, state machine definitions with timeouts, human-approval escalations, idempotency keys, resource-lock fairness
observability-traces|Tracing data processing: span tree reconstruction with missing parents and clock skew, critical path and self-time attribution, sampling decisions with tail-based rules, baggage propagation, service dependency graph with error budgets, flame graph folding from stack samples
i18n-text|Internationalization tooling with explicit tables: plural rule selection, collation with tailored weights, bidirectional run resolution on a subset, number/date pattern formatting, transliteration with context rules, grapheme-cluster-like segmentation from provided tables, width/case folding
container-images|Container/image tooling offline: OCI layer application with whiteouts and opaque dirs, image manifest/digest graph garbage collection, Dockerfile-like instruction cache invalidation, multi-arch manifest selection, tag retention policies, registry mirror sync planning, layer dedup accounting
job-queues-hpc|Batch/HPC scheduling: backfill scheduling with reservations, fair-share priority decay, job arrays and dependencies, node/partition constraints with GRES-like resources, preemption with grace periods, accounting rollups with wall-clock rounding
spreadsheets|Spreadsheet engines: formula dependency recalculation with cycles reported canonically, A1/R1C1 reference adjustment on row/column insert/delete, range functions with blanks/text coercion rules, number format rendering, CSV import type inference, named ranges and structured references
key-value-ops|Key-value/config store operations: hierarchical key overlays with tombstones and TTL, watch/notification coalescing, compare-and-swap transaction logs, range scans with pagination tokens, snapshot/restore with incremental deltas, quota enforcement per prefix
""".strip().splitlines()
for l in AREAS:
    s,d=l.split("|",1); dom.append((s,d))
print(len(dom),"domains")
EX="""loom-link|Build a two-pass static linker for tiny banked ROM object files. Place sections respecting alignment, bank windows, same-bank calls and symbol visibility. Apply signed PC relative and split high adjusted relocations, retain deterministic map. Give actual binary image and map; cover nontrivial placement.
screen-reflow|Reflow a saved terminal emulator grid onto a different column count. Represent physical rows, explicit versus soft wraps, wide-character lead/continuation cells, trailing painted blanks and a logical cursor with pending wrap. Recompute rows and cursor/margins after width changes without splitting double cells.
turntable-cues|Author a CD mastering image inspector that computes track positions in 75-frame MSF from a multi-file CUE subset, including INDEX 00 versus inserted PREGAP, INDEX 01.., POSTGAP and per-file resets. Derive exact byte spans across mixed sector encodings; parse real cue quoting.
revision-validity|Build bitemporal reporting over a revised municipal permit ledger. Retroactive corrections split effective-date intervals and supersede earlier recordings only as of the relevant system time. Provide canonical nonoverlapping version rectangles or reports on supplied as-of query points, with cancellations and interval coalescing."""
existing=set(l.split("|")[1] for l in (ROOT/"briefs_all.txt").read_text().splitlines() if l.strip())
def work(item):
    s,d=item
    msg=f"""You design one-line briefs for ORIGINAL, difficult offline command-line engineering exercises (each will later become a ticket to implement a Python-stdlib CLI tool over local files with exact, deterministic outputs).
Domain: {d}

Write 8 briefs, each on a DIFFERENT specific technical mechanism within this domain (cover the listed examples and add your own). Each brief: 45-70 words, names the concrete artifact/format, the 3-5 interacting hard aspects (state carried across records, precedence, boundaries, ties, resets) that make naive implementations wrong, and what the tool outputs. No generic "process JSON events" ideas, no textbook puzzles, no benchmark clones, nothing offensive/attack-related. Style examples:
{EX}

Output exactly 8 lines, each `slug|brief` where slug is a distinctive lowercase hyphenated name of 2-4 words (no numbering, no extra text)."""
    for i in range(3):
        try:
            body,reason,usage,_=chat([dict(role="user",content=msg)],"d",3000,0.9,False)
            out=[]
            for l in body.splitlines():
                l=l.strip().lstrip("-*0123456789. ").strip("`")
                if "|" not in l: continue
                slug,b=l.split("|",1); slug=re.sub(r"[^a-z0-9-]","-",slug.strip().lower()).strip("-")
                if 3<len(slug)<40 and len(b)>120: out.append((slug,b.strip()))
            if len(out)>=5: return s,out
        except Exception as e: print("ERR",s,e)
    return s,[]
res=[]
with F.ThreadPoolExecutor(64) as ex:
    for s,out in ex.map(work,dom):
        for slug,b in out:
            if slug in existing: slug=slug+"-"+s.split("-")[0]
            if slug in existing: continue
            existing.add(slug); res.append(f"x-{s}|{slug}|{b}")
random.Random(11).shuffle(res)
(ROOT/"briefs_x.txt").write_text("\n".join(res)+"\n")
print(len(res),"new briefs")
