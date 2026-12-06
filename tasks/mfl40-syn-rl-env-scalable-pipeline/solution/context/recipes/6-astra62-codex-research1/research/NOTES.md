# Research log (UTC, 2026-11-27)

02:44:52 started. Deadline about 05:44:49. 8 H200; 32 host CPUs by quota. Read CONTEXT, the recovered code/selection and schedules of all four recipes and the actual harness. No original tasks or grader records in context. Original local reference point: 58.7 estimate, no claim to reproduce it.

02:47:10 started DeepSeek authorship, first 237 distinct briefs from permitted recipe 2 brief lists, 100 concurrent requests. New approach is to make exact executable behavior PUBLIC, then put difficulty in translating to a less expressive target, inverting a forward mapping, or improving asymptotics. Not ranking on blind-solve failures before checking conformance. SQL report bag from Python; inverse accepts any witness via public validator; scale uses public slow evaluator and independently implemented fast solver.
02:48:09 restarted the generation job in a persistent foreground tool session: the first background launch exited with no actual requests. By 02:52 the first three candidates passed independent capture; all three were in the delivery, admitted, and passed format (3/3) by 02:53. The sample.sh scheduler has begun their first real attempts. Initial authorship often omitted sections, or decorated file bodies with prose. Testing JSON-schema-constrained multi-file output and targeted model repairs vs the initial marker format. New arms: libxslt stylesheet migration, pure jq filter, SQLite materialized trigger projection, and semantically validated restricted-target compiler. These complement the three initial arms. Offline jq/lxml build verified.
02:53 concrete differential defects: cable-spool-undo-lis emitted LIS count 4 instead of 3 on three equal appends, routed-clock-fenwick gave squared moment 12 rather than 4 for a single-node case, and paged-report-slicer rewrote occurrence 0 as 2. Rejected those exact versions before admission, independent of any Qwen failure. First fixture cycle checks three seeds rather than trusting private gold for subscale/ordinary inputs. No claim that samples passing capture have passed the final quality judge.
02:57 Union of early admission snapshots growing. First finished Qwen samples (including weighted leave-one-out concordance, despite a big algorithmic speedup) solved. Wide bridge/compute APIs alone are not enough. Added constrained compiler, SQL trigger, jq and XSLT arms and split-file vs all-at-once authoring experiments. Secondary output-schema calls sometimes return literal "..." fields after a forced reasoning cutoff. Testing public model first (docstring is the ticket, fresh file per request), then independent fixture and target authors. Whole-task audit without execution evidence has a serious false-positive problem: one critic says math.gcd does not exist and a second miscalculates 10*1000003+50. Exact runtime receipts contradict both claims. Conversely the PostScript reconstruction proposal uses identity transforms; source-coordinate limits can be violated by recorded absolute points even if the original source used only permitted coordinates. Artifacts that merely pass seeded fixtures need additional scrutiny. Running blind input-profile validators for public promises, then counterexample-based adjudication.
03:00:04 Profile tests found an issue missed by BOTH positive textual reviewers: leave-one-station-concordance promises at most 20% null coordinates but a two-row fixture has BOTH missing. Optical-reel-address claims max_frame < 2^bit_width but supplies max_frame=16, bit_width=4. Large-instance-reevaluator's workload is double-encoded. These are specific fixture-derived findings to fix/adjudicate independently of hardness. Prompt-controlled schemas improved file presence but sometimes filled every field with "..."; stage-specific single-file requests started using Qwen for public spec/fixtures and DeepSeek for an independent target implementation. Most candidates still waiting for later stages; early solve fractions are subject to finished-attempt bias.

03:03:11 Actual snapshot; S/F/U are completed official result classifications (U = non-counting ending), all versions, not final grader scores:
```
method raw capture admission n admitted A+B audits guard clear guards spec ok resolved audit S F U
inverse 83 9 9 9 0 6 6 7 0 0 2 0 0
jq 31 1 1 1 1 1 1 1 1 1 1 0 0
perf 73 16 15 15 1 11 8 16 0 0 2 1 0
sql 68 7 6 6 1 6 6 6 2 2 1 0 0
synth 29 2 2 2 1 2 1 2 1 1 2 0 0
total 349 40 38 38 5 29 25 37 6 6 8 1 0
trigger 39 1 1 1 0 0 1 1 0 0 0 0 0
xslt 26 4 4 4 1 3 2 4 2 2 0 0 0
```

2026-11-27 03:16:20 UTC automated receipt snapshot: {"A+B": 14, "F": 3, "S": 29, "admission n": 93, "admitted": 91, "audits": 77, "capture": 96, "guard clear": 71, "guards": 102, "raw": 801, "resolved audit": 62, "spec ok": 58}.
03:14 First compiled-deployment differential smoke: both native SQLite and jq return [["x",2,1],["y",0,2]] on a nested keyed-list aggregation fixture. Starting real-world generated programs for both targets. This is a different feasibility strategy from relying on a model-written target to be correct. Initial compiler coverage is poor for ordinary Python features (enumerate, list comprehensions, sets, sorting by a key, helper functions); preserving failures and expanding support. Four finished-seed pilot launched on seven representative admitted snapshots (results remain pending until sample.sh finishes). Formal optimization initially passes few drafts: arbitrary data-dependent loops can't directly accept symbolic integers. No unknown SMT results admitted as proofs.

2026-11-27 03:19:21 UTC automated receipt snapshot: {"A+B": 16, "F": 5, "S": 35, "admission n": 109, "admitted": 107, "audits": 94, "capture": 112, "guard clear": 84, "guards": 120, "raw": 890, "resolved audit": 65, "spec ok": 60}.

2026-11-27 03:22:21 UTC automated receipt snapshot: {"A+B": 16, "F": 5, "S": 37, "admission n": 126, "admitted": 124, "audits": 111, "capture": 127, "guard clear": 100, "guards": 142, "raw": 952, "resolved audit": 75, "spec ok": 69}.

2026-11-27 03:25:22 UTC automated receipt snapshot: {"A+B": 19, "F": 5, "S": 42, "admission n": 138, "admitted": 136, "audits": 126, "capture": 142, "guard clear": 114, "guards": 163, "raw": 1030, "resolved audit": 90, "spec ok": 82}.

2026-11-27 03:28:22 UTC automated receipt snapshot: {"A+B": 20, "F": 5, "S": 49, "admission n": 161, "admitted": 159, "audits": 141, "capture": 163, "guard clear": 133, "guards": 194, "raw": 1089, "resolved audit": 108, "spec ok": 96}.
03:30 Approx. 45 minutes into the run: paused the split multi-section spec writer and the cross-model single-file author after their pilot cohorts. High missing/invalid-file rates or blind-target mismatches, relatively few first-pass working folders, and their Qwen samples mostly solved. Existing drafts/repairs remain in the pool. Redirecting capacity to compiled transforms, true-agent samples, XML-specific repairs and finite-domain spectral reports. Added IR expansions for real observed failure classes such as enumerate/items loops, tuple assignments, comprehensions, sorting by keys, basic text methods and pure helper calls. A native XML compiler smoke test also produced the same grouped XML tree (two summed rows) as the imperative prototype in actual libxslt.

2026-11-27 03:31:23 UTC automated receipt snapshot: {"A+B": 21, "F": 5, "S": 51, "admission n": 179, "admitted": 177, "audits": 151, "capture": 191, "guard clear": 147, "guards": 213, "raw": 1126, "resolved audit": 116, "spec ok": 103}.

2026-11-27 03:33:59 UTC automated receipt snapshot: {"A+B": 23, "F": 5, "S": 54, "admission n": 199, "admitted": 197, "audits": 172, "capture": 201, "guard clear": 156, "guards": 230, "raw": 1216, "resolved audit": 123, "spec ok": 109}.

2026-11-27 03:37:00 UTC automated receipt snapshot: {"A+B": 25, "F": 6, "S": 55, "admission n": 221, "admitted": 219, "audits": 197, "capture": 224, "guard clear": 167, "guards": 256, "raw": 1271, "resolved audit": 126, "spec ok": 112}.

2026-11-27 03:40:01 UTC automated receipt snapshot: {"A+B": 26, "F": 6, "S": 57, "admission n": 241, "admitted": 239, "audits": 219, "capture": 242, "guard clear": 183, "guards": 280, "raw": 1318, "resolved audit": 140, "spec ok": 121}.

2026-11-27 03:42:03 UTC automated receipt snapshot: {"A+B": 29, "F": 6, "S": 63, "admission n": 252, "admitted": 250, "audits": 229, "capture": 255, "guard clear": 190, "guards": 304, "raw": 1338, "resolved audit": 147, "spec ok": 127}.
03:44 Monitoring: 254 of 256 original checked versions admitted by 03:42:34; 63 solved / 69 finished sample.sh attempts. Native XSLT 2/7 solved; earlier CLI families much easier. Added 38 distinct admitted transforms/optimizations to an additional true agent cohort. Rolling publication now replaces originals with exact audited versions, excludes known unresolved drops and will prefer unique hard mechanisms at capacity. Opposite-language compilation: GNU sed 4.9 smoke passed on stateful lookup, queue and deletion, empty/duplicate record and whitespace cases; actual PostScript/Ghostscript smoke matched three nontrivial vector marks. Hard-target references do not need to be independently re-invented by a weak author. Quality caveat: an arbiter still waved away the explicit `max_frame < 2^bit_width` despite a measured equality fixture. Adding independent witness-driven final review, with stricter checks of duplicated docstrings and actual outer data type. Paused expensive whole-draft repair for the easy original families; kept targeted single-component repairs.

2026-11-27 03:45:05 UTC automated receipt snapshot: {"A+B": 29, "F": 6, "S": 66, "admission n": 279, "admitted": 277, "audits": 233, "capture": 284, "guard clear": 202, "guards": 328, "raw": 1375, "resolved audit": 148, "spec ok": 128}.

2026-11-27 03:48:07 UTC automated receipt snapshot: {"A+B": 32, "F": 6, "S": 67, "admission n": 288, "admitted": 286, "audits": 262, "capture": 290, "guard clear": 206, "guards": 341, "raw": 1403, "resolved audit": 163, "spec ok": 139}.

2026-11-27 03:51:08 UTC automated receipt snapshot: {"A+B": 34, "F": 6, "S": 68, "admission n": 312, "admitted": 310, "audits": 278, "capture": 315, "guard clear": 223, "guards": 370, "raw": 1460, "resolved audit": 169, "spec ok": 143}.
03:53 Critical correction to the pilot interpretation. Looking at the actual failed submissions exposed authoring prompt leakage in sensor-configuration-migration: no stylesheet was written on three inspected runs. Both original judges passed it. Some other instructions consisted ONLY of authoring directives plus the standardized deployment footer. Added literal prompt-source overlap and role/directive checks to every delivered version and excluded their original failure evidence from subsequent difficulty ranking. Clean sensor variant undergoing re-admission and a separate four-seed cohort. Earlier solve counts remain reported as observations of those development versions.

2026-11-27 03:54:09 UTC automated receipt snapshot: {"A+B": 35, "F": 6, "S": 71, "admission n": 328, "admitted": 326, "audits": 285, "capture": 332, "guard clear": 238, "guards": 393, "raw": 1508, "resolved audit": 174, "spec ok": 146}.

2026-11-27 03:57:11 UTC automated receipt snapshot: {"A+B": 35, "F": 6, "S": 74, "admission n": 345, "admitted": 343, "audits": 285, "capture": 350, "guard clear": 251, "guards": 415, "raw": 1529, "resolved audit": 188, "spec ok": 156}.
03:58 350 packages captured; 344/346 original admissions passed at latest snapshot, 74/80 development Qwen attempts solved. Four of six failures are the contaminated sensor snapshot (three seeds from controlled k4 plus first seed from original k1); do not project these onto corrected text. Stopped the remaining original-format joint writer and targeted rewriter after their pilot/repair pools, as the compiled families yield better admission per incremental successful draft and old families mostly solve. GNU Make native word-plan compiler smoke compared stable duplicate handling and update/lookup semantics on three jobs in the actual binary. Investigating a syntax-level alternative for the printer family where FLOW authors confused display-list expression constructors with literals. Public promise transcribers and ultimate arbiter can miss authoring instructions; static source lint now runs separately from both.

2026-11-27 04:00:13 UTC automated receipt snapshot: {"A+B": 35, "F": 6, "S": 76, "admission n": 358, "admitted": 356, "audits": 285, "capture": 361, "guard clear": 273, "guards": 443, "raw": 1547, "resolved audit": 194, "spec ok": 160}.

2026-11-27 04:00:43 UTC automated receipt snapshot: {"A+B": 35, "F": 6, "S": 76, "admission n": 358, "admitted": 356, "audits": 285, "capture": 362, "guard clear": 276, "guards": 446, "raw": 1550, "resolved audit": 194, "spec ok": 160}.

2026-11-27 04:03:47 UTC automated receipt snapshot: {"A+B": 35, "F": 6, "S": 78, "admission n": 368, "admitted": 366, "audits": 285, "capture": 370, "guard clear": 306, "guards": 493, "raw": 1568, "resolved audit": 202, "spec ok": 168}.

2026-11-27 04:06:50 UTC automated receipt snapshot: {"A+B": 40, "F": 6, "S": 78, "admission n": 377, "admitted": 375, "audits": 300, "capture": 378, "guard clear": 336, "guards": 536, "raw": 1585, "resolved audit": 210, "spec ok": 175}.
04:06 New experiments: controlled declaration/field grammar in a GNU Make 4.3 build preflight, compiled pure Make vs ordinary Python; two-stage XML reconciliation with source and directive documents and at least three observable same-primary/different-rules pairs; distinct original/derived lineage keeps at most one. The new mutation experiment tries public-prototype tie/branch/arithmetic mistakes, starting with shipped inputs, then selects legal new opaque workloads that distinguish an initially surviving error. First concrete hit: safe-batch-move-checkpoint had a new case exposing an initially surviving mistake among 41 evaluated mutants. A separate native/reference probe and final whole-project review precede promotion. The true harness is unchanged; only short author-side Qwen audit calls are routed to its less full data-parallel replica. Local Qwen completions are still concentrated in easier tasks; several native cohorts are generating substantial trajectories.

2026-11-27 04:07:14 UTC automated receipt snapshot: {"A+B": 41, "F": 6, "S": 78, "admission n": 377, "admitted": 375, "audits": 309, "capture": 380, "guard clear": 337, "guards": 537, "raw": 1591, "resolved audit": 212, "spec ok": 176}.

2026-11-27 04:10:18 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 80, "admission n": 386, "admitted": 384, "audits": 316, "capture": 387, "guard clear": 349, "guards": 563, "raw": 1607, "resolved audit": 222, "spec ok": 186}.

2026-11-27 04:13:21 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 82, "U": 1, "admission n": 392, "admitted": 390, "audits": 317, "capture": 394, "guard clear": 361, "guards": 581, "raw": 1629, "resolved audit": 226, "spec ok": 188}.

2026-11-27 04:16:25 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 85, "U": 1, "admission n": 403, "admitted": 401, "audits": 319, "capture": 407, "guard clear": 368, "guards": 595, "raw": 1661, "resolved audit": 229, "spec ok": 190}.

2026-11-27 04:17:40 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 85, "U": 1, "admission n": 409, "admitted": 407, "audits": 322, "capture": 409, "guard clear": 369, "guards": 601, "raw": 1668, "resolved audit": 229, "spec ok": 190}.

2026-11-27 04:20:46 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 88, "U": 1, "admission n": 410, "admitted": 408, "audits": 326, "capture": 413, "guard clear": 380, "guards": 617, "raw": 1696, "resolved audit": 233, "spec ok": 193}.

2026-11-27 04:23:51 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 89, "U": 1, "admission n": 417, "admitted": 415, "audits": 330, "capture": 420, "guard clear": 387, "guards": 627, "raw": 1729, "resolved audit": 240, "spec ok": 200}.

04:17–04:24 UTC: Found a real false-positive source in the similarity judge: a free-text multi-candidate answer compared two neighbors rather than the purported base. Replaced parsing by one schema field per other slug, and separately recheck earlier positive decisions on just TWO complete project summaries with public code. Positive legacy lines are not a delivery veto by themselves. Confirmed the fifth early XSLT failure (hierarchical-numbering-reset) also lacked the required stylesheet and had copied authoring-role instructions; none of these five is clean evidence for hard XSLT. Submission checker: all 366 current folders passed. Added a holdout-diagnosis arm that translates alleged input conflicts into executable checks over all three seeds before adjudication, and an attempt-work table with completed tokens and tool calls, distinct from unfinished status.

04:20–04:23: Began a separate SQLite latency experiment: a readable parameterized reference SELECT, native materialization and incremental maintenance under edits. Cost is explicitly specified via SQLite progress callbacks; compare the real optimized query to a second live baseline database at every read, measure an additionally indexed naive query, and require the deployed seed to exhibit a budget violation with real rows. Wrote 32 different engineering briefs, launched 27 author workers. The smoke run showed that a one-column aggregation on 5,400 rows takes only 162 x 100 VM steps and is under the 240-callback budget: the actual generator rejects workloads like that. Restored several legitimate Make language idioms (empty vectors and dynamic prefixes first); real GNU Make differential check retained.

2026-11-27 04:26:57 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 90, "U": 2, "admission n": 427, "admitted": 425, "audits": 333, "capture": 432, "guard clear": 395, "guards": 639, "raw": 1749, "resolved audit": 244, "spec ok": 204}.

2026-11-27 04:30:02 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 90, "U": 2, "admission n": 435, "admitted": 433, "audits": 335, "capture": 435, "guard clear": 403, "guards": 650, "raw": 1761, "resolved audit": 246, "spec ok": 205}.

2026-11-27 04:33:07 UTC automated receipt snapshot: {"A+B": 41, "F": 7, "S": 94, "U": 2, "admission n": 437, "admitted": 435, "audits": 336, "capture": 438, "guard clear": 409, "guards": 661, "raw": 1772, "resolved audit": 248, "spec ok": 207}.

2026-11-27 04:36:13 UTC automated receipt snapshot: {"A+B": 42, "F": 7, "S": 94, "U": 6, "admission n": 441, "admitted": 439, "audits": 338, "capture": 442, "guard clear": 416, "guards": 672, "raw": 1778, "resolved audit": 251, "spec ok": 210}.

04:28–04:37 UTC: The isolated pair check overturned a number of overbroad first-pass comparisons; in several the actual compared computational objects differed (e.g. plan selection versus simulation). A strict small work-cap pilot for SQLite window-function extensions is now running: each candidate requires a real C++ rescan to hit the 12s CPU soft limit and native two-stack implementation to pass with headroom, direct Python checks and a differently parenthesized segment tree. The manually constructed rotary-probe-window agreed on 1,650 small frame values, four full-scale reports tested, 327 range-tree values cross-checked, slow SIGXCPU (11.80s measured child usage), maximum fast invocation 0.531s. A native negative control is stronger evidence than assuming a Python vector loop will be too slow.

The no-hints holdout identified real bugs in previously accepted/reviewed tasks: one demanded an uninstalled /work/program.py, another assigned the author’s /work/scenarios.py generator to the solver. In bounded-bend-routing the repaired issue allowed overlaps/interior endpoints whereas the old public model docstring still disallowed them. The table-swap SQL view dropped a one-row orphan inspection which its public Python policy retains; reproduced on a real SQLite database, corrected via LEFT JOIN, explicit null/ID semantics and a targeted fixture. The source-path scanner found 43 exact duplicated host paragraphs and several extra artifact filenames in the then-current 380+ folders. Added automated reconciliation and version-specific desk rulings. Pending traces show substantial REAL completed work, but at this stage all 22 clean finished attempts reaching 32k completion tokens solved: long work is not a failure label or a validated screening proxy.

2026-11-27 04:39:18 UTC automated receipt snapshot: {"A+B": 42, "F": 7, "S": 95, "U": 6, "admission n": 447, "admitted": 445, "audits": 341, "capture": 451, "guard clear": 428, "guards": 688, "raw": 1793, "resolved audit": 256, "spec ok": 214}.

2026-11-27 04:42:35 UTC rolling publication: 382 folders; 209 exact audited admissions; 454 original official receipts, 112 actual agent ending receipts; work census: 162 censored.

2026-11-27 04:46:36 UTC rolling publication: 387 folders; 214 exact audited admissions; 458 original official receipts, 113 actual agent ending receipts; work census: 161 censored.

04:48 UTC: Capped the original nested Make author at 31 returned/4 captures, retired the older-brief IR workers, and stopped new one-shot and untargeted witness proposals after 68 measured one-shot implementations and 28 reproduced Qwen winners. Their saved results remain. Directed effort to a Python-shaped Make policy grammar, original distinct packaging briefs, late whole-task quality coverage, native windows and true conditional/scale difficulty. No official agent attempt was cancelled.

2026-11-27 04:50:28 UTC rolling publication: 394 folders; 221 exact audited admissions; 468 original official receipts, 113 actual agent ending receipts; work census: 169 censored.

2026-11-27 04:54:28 UTC rolling publication: 400 folders; 232 exact audited admissions; 482 original official receipts, 116 actual agent ending receipts; work census: 170 censored.

04:53 UTC: Both manually designed indexed-live-report tasks passed the three-seed SQL differential and work threshold. Deployed indexed baseline maxima were 1,541 and 15,802 progress callbacks, optimized read peaks 1/1 and edit peaks 13/4. The healthy-case fallback now evaluates artifact and role conflicts on every version before ranking the versions of one task; a broken latest alternative cannot discard its individually admitted predecessor.

2026-11-27 04:58:26 UTC rolling publication: 400 folders; 232 exact audited admissions; 488 original official receipts, 117 actual agent ending receipts; work census: 169 censored.

05:00 UTC: Paused further base XML/SQL IR author dispatch ([['flowwork.py', 'xml-seeds', '84'], ['irwork.py', 'ir-fresh', '62']]) after reaching a complete rolling 400 with 232 exact reviewed versions. Kept downstream reconciliation, rarer native families, build/admission, semantic audits and all genuine agent attempts running. Five more manually derived ordered native-window metrics passed independent CPython values, segment-tree order, and a real 12-CPU-second rescan control; the optimization and the counters were not inferred from an unfinished rollout.

2026-11-27 05:02:20 UTC rolling publication: 400 folders; 224 exact audited admissions; 502 original official receipts, 121 actual agent ending receipts; work census: 170 censored.

2026-11-27 05:06:17 UTC rolling publication: 400 folders; 228 exact audited admissions; 503 original official receipts, 124 actual agent ending receipts; work census: 166 censored.

05:09 UTC: New exact-hash experiments measure evidence-before-verdict versus same-order control, and real two-document semantic contrasts on disputed native policies. The first 25 contrast decisions all failed capture or independent review; a plausible extra example does not fix a false original semantic promise. Two literal-identifier bugs were corrected at the code and fixture level. A branching palindrome-revision audit and add/remove weighted parity-link history both passed independent certificates, real 18 CPU-second direct controls and measured optimized headroom.

2026-11-27 05:10:20 UTC rolling publication: 400 folders; 240 exact audited admissions; 514 original official receipts, 127 actual agent ending receipts; work census: 166 censored.

05:11 UTC: Three of the four resamples of the clarified sensor migration have already solved; its contaminated parent had only one solve in the matched four-seed batch. This is direct evidence that removing a role/deliverable discrepancy made the task easier for the 27B. First close-name pair checks now compare the actual two projects individually. Final ranking reduces, but does not equate to ground truth, corroborated exact negative quality signals.

2026-11-27 05:14:06 UTC rolling publication: 400 folders; 242 exact audited admissions; 521 original official receipts, 129 actual agent ending receipts; work census: 165 censored.

2026-11-27 05:18:04 UTC rolling publication: 400 folders; 242 exact audited admissions; 524 original official receipts, 132 actual agent ending receipts; work census: 170 censored.

2026-11-27 05:22:07 UTC rolling publication: 400 folders; 255 exact audited admissions; 532 original official receipts, 135 actual agent ending receipts; work census: 168 censored.

05:23 UTC: Follow-up to the raw all-file reviewer: initialized new Qwen-only exact-variant audit and classical pinned GNU ld families. Although 36/36 original ELF overlay cases matched the model, a separately constructed four-object scenario with two empty banks exposed GNU ld's OVERLAY LMA inference: bank b was 0x600000, required 0x9020. The sorting concern that generated the probe was not itself the bug. I replaced inference with explicit AT expressions, added every empty/nonempty bank mask, and checked 104 independent permutations/multi-seed profiles on the native linker before another official admission. Started ten exact native Qwen attempts. New algebraic/directed-walk restoration tasks passed independent small and large certificates; their naive evaluators separately exceeded 18 CPU seconds. Repaired a shadowed helper name that temporarily prevented the rolling selector from updating; the prior admitted delivery remained intact during that interval.

2026-11-27 05:26:06 UTC rolling publication: 400 folders; 269 exact audited admissions; 536 original official receipts, 138 actual agent ending receipts; work census: 166 censored.

2026-11-27 05:30:02 UTC rolling publication: 400 folders; 273 exact audited admissions; 544 original official receipts, 143 actual agent ending receipts; work census: 173 censored.

2026-11-27 05:34:03 UTC rolling publication: 400 folders; 288 exact audited admissions; 548 original official receipts, 148 actual agent ending receipts; work census: 164 censored.

05:37 UTC: Added two actual OpenType/TrueType and two ICU 72.1 policy projects; all four passed the offline admission. With three-seed capture the font shaper matched 189+231 independent observations, the collator/segmenter matched 72+216; all 12 mutated artifacts were distinguished. Each native policy family received fresh real sample.sh jobs. A new streaming GNU sed filter lowered a legal maximum-profile workload from 22.435 to 1.856 CPU seconds and passed 360 independent input checks. Per-assignment factor ledgers exposed signed and composite cost terms, and caught a bug in my new AST lowering, subsequently fixed. The follow-up experimental public cards prohibit adopting a reviewer's voice and check input promises on the instantiated cases. Started checking original high-risk cards for the same problem.

2026-11-27 05:37:59 UTC rolling publication: 400 folders; 283 exact audited admissions; 552 original official receipts, 151 actual agent ending receipts; work census: 172 censored.

2026-11-27 05:41:59 UTC rolling publication: 400 folders; 284 exact audited admissions; 559 original official receipts, 155 actual agent ending receipts; work census: 170 censored.

05:42 UTC: The native/optimizer candidates now include an additional checked inside-outside optical strip problem: 63 small comparisons, 9 reduced and 9 large independent height-walk certificates; direct enumeration exceeded 18 CPU seconds. I also reproduced a false negative on the libtool graph issue: its reference defines an optional elimination budget, but every installed call omits the option (default None), and a runtime wrapper observed None on every public example query. This is distinct from actual specification faults in the earlier domain description. Began final publication lock and exact-content verification.

05:43:52 UTC: Final 400 frozen and byte/mode/path-verified against original check_tasks.sh receipts; 291 additionally have exact-version local specification decisions. Re-ran the supplied format checker independently (400/400, zero beyond cap), checked unique hashes, confirmed duplicate exclusions and all per-folder resource/file limits. Exact terminal results at freeze: 12 solves, zero finished failures, eight other endings. This subset is completion- and selection-biased and does not estimate the hidden grade. All 400 per-project archive hashes and official receipts are in measurements/delivery-admission-ledger.tsv.
