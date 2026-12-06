# Terminal environment research
Measurement snapshot: 2026-11-27 05:43:40 UTC. The delivery contains **400 tasks**. The original-candidate pipeline admitted 558 of 560 candidates it checked, and 291 selected versions have an additional recorded specification decision tied to their admitted contents. Across development versions, Qwen solved 111 of 118 finished attempts. Later specialist and revised tasks have much less finished evidence. These are measurements of this run, not the hidden grader's score.

## 1. Earlier recipes and their limits
1. Recipe 1 (58.7 estimated): combined earlier briefs and ~1,400 new briefs. One DeepSeek ticket/reference/scenarios call, captured reference outputs; rule floor raised from 10 to 16 at minute 54. Hash-linked admission, blind solvers, differential arbitrations, two judges, ~330 instruction rewrites and Qwen agent pilots. First 400 at minute 110, final set at 157, last edits at 162, stopped at 165. Ranking blind failure also selected specification mistakes; ~250 final texts lacked a completed deep audit. Current judge rejected ~2/3 of Qwen failures vs ~1/7 of successes.
2. Recipe 2 (53.8 then 46.8 estimated on the same delivery): seeded bespoke families (CLI, relational, repo repair, performance, planners, artifact interoperability). Reference capture, review/repair, independent one-shot solve, mutation/public-command tests, differential diagnosis, duplicate screen and exact-version admissions. At minute 68 the team switched to immediate live admission and a staged pipeline; only reached 400 at minute 168 of 180. Scarce exact-version Qwen evidence. Gold captured from one program proves repeatability, not agreement with English.
3. Recipe 3 (48): whole-task author/repair up to three tries, review/near-dup. Minute 32 pivot after easy pilot to >=15 rules, multiple deliverables and randomized hidden oracle; hardening and review stages, final instruction cleanup. Later pilots still 12/17 and 20/31 solved; delivered 400 and stopped at ~152 minutes without using its difficulty swap script. Good admission/clarity did not ensure difficulty.
4. Recipe 4, current solution (44.0; 392 delivered): two model idea waves, DeepSeek whole-task authoring, admission plus up to three repairs. Grew to 18+ rules, extra randomized cases, XL 45–60-rule rewrites, Qwen then DeepSeek proxy judge and text-only fixes. Waves ~17–43 min, hardening at ~51 min, initial delivery ~80 min, XL at 94 min, final at ~169 min. Fixed-time cutoffs depend on throughput. The earlier seven-item judge proxies miss semantic disagreements; the same recipe scored 64 before the judge change.

## 2. What the quality judge rejects
The current grader asks whether the public task fixes all requirements that affect the tests, actual data and reference. The context's audit found material mismatches in 28 of 30 earlier tasks. A difficult blind solve cannot distinguish an algorithmic hurdle from a missing premise.
* Independent execution caught cable-spool-undo-lis counting four length-one subsequences for three equal appends; routed-clock-fenwick computed a squared phase moment of 12 instead of 4 on one node. Capturing reference gold without a second executable definition would have enshrined those wrong answers.
* The blind public-input validator found a numeric conflict BOTH textual reviewers missed: leave-one-station-concordance promised at most 20% missing coordinates but had a 100%-missing two-station case. Optical-reel-address stated max_frame < 2^bit_width but had equality (16, width 4); large-instance-reevaluator mixed an outer JSON string with an object-oriented description. These are interpretations a solver should not have to guess. Guard flags carry concrete inputs, but the *guard's interpretation* still needs checking.
* The structured-postscript-stack identity reconstruction can put absolute points outside the legal source range when the original used transformations. Passing a few generated examples cannot prove a general inverse.
* Textual critics are fallible: one said math.gcd does not exist on Python 3.12; another computed 10*1000003+50 as 1000080 instead of the worked example's correct 10000080. An exact capture receipt refutes claims of an actual fixture execution error. It does NOT excuse contradictory prose. More detailed diagnostics, targeted differential witnesses and final-text review address different error modes.

A full-file review of our own candidates exposed several distinct defects. The bounded-bend routing issue expressly allowed overlapping rectangles and endpoints inside an obstacle, while its shipped Python docstring forbade both. A partition enumerator demanded `/work/program.py` in addition to the actual installed command; an SVN ticket asked the solver to create the author's `/work/scenarios.py`. Two positive textual votes missed the author/solver role error in a sensor migration. These disagreements survive a successful build, oracle and numerical fixture check. The selector now checks paths, role directives and confirmed defects on each available *version* before comparing alternatives.

In table-swap-migration the baseline Python promised one row per inspection. For the schema-legal row (7,999,'2024-01-01') without any asset, its reference SQL inner join returned no rows. This is a real counterexample even if the original scenarios did not generate it. The correction changes the join, publishes the orphan/NULL policy and adds that input to the verifier. Conversely, the matrix-update pilot's actual evidence is a mismatched digest on a large update stream after passing small checks; a reader's speculation about the exact algebraic mistake is not proof. Its earlier conflicting CPU budgets also had to be repaired independently of the scale failure.

A scan of actual public outputs found three with dollar-prefixed tokens. One was the legitimate Nix string $out; two were accidental unexpanded variables such as $sid and $newTrainId. One policy-derived rewrite had *described the bug as expected behavior*. That is internally consistent but poor engineering. I replaced the faulty source and native semantics in both cases, executed 100 cases on five seeds per project, and included regressions for duplicate declarations, cycles, numeric limits, duplicate references and stable sorting. A model then wrongly said Python dict comprehensions keep the first duplicate key. Directly exercising two declarations with DIFFERENT values refuted that allegation; all three independently written results agreed.

A no-hints reviewer objected that GNU ld's equal-key resources might be unstable. A separately constructed input confirmed their order, but the very same input exposed a different bug: with only bank a populated, bank b's load address was 0x600000 instead of the required 0x9020. The original three-seed suite compared 36 successful links without hitting this combination. I excluded the original, specified empty-bank behavior with a numeric example, used explicit load-address expressions for all banks and exercised 104 native links, including all 24 orderings of four equal-key inputs and all eight occupancy masks. This is why a judge's proposed counterexample is useful even when its diagnosis is wrong.

The phi-move issue called both cost coordinates nonnegative even though its worked result literally displayed -5; the XDR issue described only a fragment-count penalty where the public code also charges a variance term. A selective-input guard cannot fix either mistake: output semantics need an independent check. A per-assignment diagnostic ledger made cost components inspectable, but feeding a prior criticism to the new writer sometimes produced an argument with the reviewer instead of a user-facing task. The reviewer accepted some of these. I added a delivery-level check for this failure and tried composing a new card from the public code alone.


## 3. Methods and measurements
SQL: ordinary Python is a normative live report, deployed as SQLite views. Trigger: materialized projections must agree on *every prefix*, including empty. Inverse: a public forward encoder and validator accept any preimage. Synth: compile to a different bounded target and check behavior over the whole finite public query profile. Perf: public slow oracle, independently optimized reference, small differential and full-scale cases with an explicit CPU budget. jq and XSLT: native portable filter/stylesheet vs public imperative transform (XML checked structurally).
Formal optimization (opt): specialize a bounded integer program into SMT, establish a closed lexicographic bound and independently rule out a better score, check small cases by complete enumeration where feasible. Any optimal witness accepted. Compiled SQL/jq (irsql/irjq): automatically specialize a task-specific procedural prototype into a native view/filter. This can implement a hard domain algorithm even if a model cannot independently translate it. Still compare actual native outputs against the Python prototype on multiple fixture seeds. Formal XML compilation (flowxml) generates readable procedural policy and a standalone XSLT 1.0 reference from the same domain terms, checked in actual libxslt. Cost spectra (levels/pareto) derive ordinary public full-plan scoring and private local-factor evaluation from the same authored effects; sparse variable elimination counts complete plans and is checked by exhaustive enumeration and alternate elimination orders.

|Task family|Drafts returned|Capture passed|Admitted / checked (original)|Two text reviews accepted / completed|Evidence-based spec OK / decided|Qwen solved / finished|Other ended|
|---|---:|---:|---:|---:|---:|---:|---:|
|flowxml|294|137|137 / 137|18 / 87|57 / 58|10 / 10|12|
|fontshape|2|2|2 / 2|0 / 2|0 / 0|0 / 0|0|
|icupolicy|2|2|2 / 2|0 / 2|0 / 0|0 / 0|0|
|indexlog|29|4|4 / 4|0 / 4|0 / 0|0 / 0|0|
|inverse|195|36|36 / 36|2 / 36|28 / 36|18 / 18|2|
|irjq|67|21|21 / 21|1 / 18|15 / 16|2 / 2|1|
|irsql|167|61|61 / 61|4 / 41|32 / 37|4 / 4|2|
|jq|107|5|5 / 5|3 / 5|4 / 5|7 / 7|0|
|ldpolicy|2|2|2 / 2|0 / 2|0 / 0|0 / 0|0|
|levels|81|29|29 / 29|1 / 22|12 / 14|0 / 0|1|
|make|59|4|4 / 4|0 / 2|0 / 2|0 / 0|4|
|opt|75|8|8 / 8|1 / 8|7 / 8|3 / 3|1|
|pareto|81|20|20 / 20|0 / 14|5 / 8|0 / 0|0|
|perf|185|49|47 / 49|2 / 49|36 / 46|17 / 19|5|
|printps|93|44|44 / 44|2 / 14|4 / 4|0 / 0|5|
|proofscale|32|9|9 / 9|1 / 7|0 / 0|0 / 0|0|
|sed|93|42|42 / 42|0 / 16|7 / 10|1 / 1|2|
|sql|172|29|29 / 29|3 / 29|20 / 29|17 / 17|2|
|synth|116|9|9 / 9|3 / 9|9 / 9|10 / 10|0|
|trigger|103|15|15 / 15|1 / 14|11 / 14|12 / 12|0|
|windowabi|29|6|6 / 6|2 / 5|0 / 0|0 / 0|0|
|xslt|114|26|26 / 26|6 / 26|23 / 24|10 / 15|0|
|total|2098|560|558 / 560|50 / 412|270 / 320|111 / 118|37|

|Authoring experiment|Started (briefs instantiated)|Drafts returned|Capture pass|Admitted original|Spec OK|Qwen solved / finished|
|---|---:|---:|---:|---:|---:|---:|
|Joint authorship, textual section markers|237|184|47|46|36|22 / 24|
|Joint authorship, constrained JSON|650|637|99|98|85|53 / 58|
|Separate public definition/inputs, blind target|163|52|9|9|7|9 / 9|
|One file per call across two models|165|119|14|14|8|7 / 7|
|Symbolic optimization from one program|75|75|8|8|7|3 / 3|
|Compiled portable deployment|259|233|82|82|65|6 / 6|
|Formal XML migration compilation|228|183|106|106|74|10 / 10|
|Counted cost spectra with pin queries|176|162|49|49|41|0 / 0|
|Compiled line-oriented maintenance filter|93|93|42|42|30|1 / 1|
|Printer vector preflight procedure|115|93|44|44|16|0 / 0|
|Make include packaging/build policy|32|32|4|4|1|0 / 0|
|Build-plan policy using statement syntax|27|27|0|0|0|0 / 0|
|Manually derived large-scale algorithms and independent certificates|9|9|9|9|2|0 / 0|
|HarfBuzz/OpenType font policy compared with standalone geometry and glyph evaluator|2|2|2|2|0|0 / 0|
|Native ICU collators and boundary grammars compared with independent string models|2|2|2|2|0|0 / 0|
|Real native ELF link policies with differentiated alternative scripts|2|2|2|2|1|0 / 0|
|Hand-derived interleaved native SQL reports|4|4|4|4|3|0 / 0|
|Hand-derived ordered native window metrics|6|6|6|6|4|0 / 0|
|Native SQLite window extension, associative summary and independent metric|26|24|1|1|1|0 / 0|
|SQLite live reporting with measured indexed-baseline work|27|27|2|2|1|0 / 0|
|Certified scale workloads with measured slow baseline|28|26|3|3|0|0 / 0|
|Composed migration, FLOW rules|100|68|22|22|5|0 / 0|
|Composed migration, Python rules|56|43|9|9|2|0 / 0|

“Drafts returned” includes malformed/placeholder drafts, not just complete folders. Capture counts materialized candidates after allowed repairs. Admission uses check_tasks.sh: oracle twice, fresh start twice, solved re-grade, touch probe. Original and rewritten versions are not interchangeable. Textual A+B is the initial two-reader development screen; evidence-based acceptance includes the subsequent profile/differential/audit stage. Qwen numbers are *finished attempts* from sample.sh across development versions and seed cohorts; the family table's 'spec OK' is the original resolution route, the author table additionally counts the direct policy-writing route; other endings and still-running attempts are not failures. Finished-attempt selection bias matters in early snapshots. The two tables slice the same experiments, not additive totals.

The original joint author frequently stopped after one file or hit the output cap. JSON-schema grouping makes fields present but sometimes all values are literal ellipses. Independent target implementation exposed actual disagreements even when authoring was slower. A direct textual negative is noisy, and a direct positive misses out-of-domain fixture data. The blind public-promise transcriber makes the latter measurable. The optimization pilot is losing cases to unsupported decision-dependent Python control flow and non-varied feasible objectives; these are counted as failed authoring/capture rather than successful environments.

A failure-mode audit changed the interpretation of the early XSLT signal. In sensor-configuration-migration seeds 2–4 of the initial four-seed cohort reached a wrong submission with no /work/migrate.xsl at verification; seed 1 solved that cohort, although a separate seed-1 pilot also failed. The issue actually began with “Write the domain-specific part…” and “Return exactly TICKET, CONTRACT, PROGRAM, SCENARIOS sections”; both initial text readers voted PASS and the numerical input guard was clean. Token/fixture checks cannot detect a wrong role or requested deliverable. A source-overlap scan found authoring directives in 15 original candidates at the time, including SQL tickets whose entire domain paragraph was missing. Such versions are now excluded, and their old failures are not transferred into revised-task difficulty rankings. We manually aligned the sensor recovery issue to the real XML input, lookup and ID order, re-admitted it and scheduled a fresh four-seed comparison.

Independent whole-task holdout: 83/114 exact versions passed the no-hints criterion. It saw every distinct file; long folders were chunked with the issue alongside the code. Of the negative versions separately decided so far, 11 had a confirmed material conflict, 9 were refuted, and 0 remained disputed. Different development-stage versions can have different verdicts.

|Group of exact versions|Versions|Holdout rejections / reviewed|Static role or extra-path flags / inspected|Negative original development votes / exact matched votes|Qwen whole-folder rejects / reviewed|
|---|---:|---:|---:|---:|---:|
|At least one finished failure|4|3/4|2/4|5/8|3/4|
|Only finished solves|93|8/28|15/93|109/178|54/82|

The unit here is a distinct task hash, not an attempt. The development-vote column uses individual reader votes, so it can contribute two votes per version. Strong completion bias and initially sparse holdout coverage preclude an extrapolated score. A role-contaminated original sensor cohort had one solve and three failures; a separate run of seed 1 also failed. The resampled clean issue is a different version.
At a threshold of 32,000 reported completion tokens already spent on an editorially clean trace, 33 solves and 0 failures had finished, 7 other runs had ended, and 81 were still active. Long-running agents are censored observations; the observed training set gives no reason to count them as failed. HTTP timeouts and context-window errors also do not count.

Additional specification methods: independent all-file Qwen readings passed 343/767 exact versions (original and revised). This reader has no task-solving tools and its votes are never counted as agent attempts. 14/145 focused consistency reviews passed on already guard-clean original versions. 64 originals also met the stronger passport rule (two exact-hash positive readers, executable clean guard, no competing confirmed rejection, path/role/duplicated-budget checks). Fresh public typed profiles were accepted after capture and independent review in 35/55 completed decisions. The typed predicate must admit the real generator on multiple seeds, reject unrelated outer types, be solver-visible and general, and pass its own offline admission. Targeted limit corrections passed 10/23; artifact-path/docstring/duplicate-paragraph reconciliations passed 52/59, of which 18 removed stale duplicated public docstrings.

PostScript authoring comparison: ordinary Python prototype 33 captures from 60 returned modules; nested FLOW policy 11 from 32. Both use the same actual Ghostscript acceptance, including a minimum number of varied geometric marks. Structured syntax often misplaced variables in literal lists, giving vacuous drawings. These cohorts were not randomized across the whole run. The isolated-pair confirmation reviewed 107 two-task pairs and changed 35 grouped decisions. These are changes in a screening opinion, not measured hidden-judge accuracy.
Completed failure diagnoses using verifier output and terminal actions: ARTIFACT 5, ALGORITHM 2. These are attributed diagnoses, not extra attempts.

|Intrinsic challenge experiment|Materialized|Passed admission|Passed at least one completed spec route|Real Qwen solves / finished|Specific numerical control|
|---|---:|---:|---:|---:|---|
|fontshape|2|2|0|0 / 0|Build an actual TrueType face and run HarfBuzz. Cross-check glyph order, native advances, XY offsets and feature flags against independent component and run models.|
|icupolicy|2|2|0|0 / 0|Compile actual ICU collator/boundary rules, checking native results and at least three differentiated erroneous rule sources.|
|ldpolicy|2|2|1|0 / 0|Assemble and link real ELF images; compare section bytes, LMA/VMA and symbols, and distinguish three alternative ld scripts.|
|proofscale|9|9|2|0 / 0|The direct Python baseline must hit an 18s CPU timer; both the optimized program and a constructive certificate must agree with the direct evaluator at reduced scale.|
|indexlog|4|4|3|0 / 0|A baseline SELECT in a conventionally indexed DB must exceed 440 progress callbacks in the deployed job; 240 are allowed. Optimized reads must have headroom and agree after interleaved writes.|
|windowabi|6|6|4|0 / 0|A compiled C++ full rescan must hit a 12s CPU limit. Independent Python frame evaluation, native two-stack aggregation and segment-tree parenthesization check value and order.|
|make|4|4|1|0 / 0|Native GNU Make 4.3 with no available shell; compare cascaded word/ownership operations and actual host PLAN in multiple fixtures.|
|sed|42|42|30|1 / 1|GNU sed with a normal stream, map/queue state and exact output bytes; verified on three seeds including empty documents when legal.|

I tested whether a judge source of noise was asking for its verdict before it had written down evidence. The same Qwen reader, exact folder, no-hints prompt, 750-token ceiling and temperature of 0.12 were used throughout. Sampling was stratified by family and first vote, not representative of all tasks. The planned evidence-first reread and same-order controls were shuffled before dispatch. Every tier is recorded by hash.

|Reread|Completed / assigned|Pass to fail|Fail to pass|Retained vote|Actual response used requested key order|
|---|---:|---:|---:|---:|---:|
|Evidence before verdict|95 / 105|17|19|59|95|
|Repeat original verdict-first|35 / 35|2|2|31|35|

Agreement measures repeatability, not correctness. We did not promote versions solely because changing the output order caused a PASS. A sample of exact native outputs or a mathematical proof can decide particular objections without treating either vote as ground truth.

|Later revision route|Decisions|Accepted exact spec|Of these passed archive admission|Exact Qwen solves / finished|Delivered through route|
|---|---:|---:|---:|---:|---:|
|Consistent component annotations and installer text|12|7|6|0 / 0|2|
|Blind domain card plus independently executed input guard|25|9|7|0 / 0|6|
|Streaming buffer correction after maximum-profile timing|1|1|1|0 / 0|1|
|Per-assignment component ledger plus domain correction|29|25|25|0 / 0|10|
|Native semantic correction with new regressions|2|2|2|0 / 0|1|
|Residual-domain exhaustive pin certificate|43|9|9|0 / 0|9|
|Executable corroborating contrast|95|4|4|0 / 0|4|
|Independent semantic repair with a direct counterexample|2|2|2|0 / 0|2|
|Published general domain predicate|55|35|34|0 / 0|23|

The contrast route has 95 author responses; 40 pairs so far isolated a changed fact and had two different observable results confirmed by the actual substrate-native reference and public model. The issue and both actual results become public; the same new pair is added to verification. No-change, overbroad, malformed and reviewer-rejected cases count as unsuccessful, even when the old version had an admission.

Native packaging recovery handled standard Python annotations/classes, inferred missing scalar metadata from an actual empty-frame call, and normalized only unambiguous empty parameter placeholders. 0/33 retries cleared all of the unchanged substantive semantic/work gates; mechanical syntax repairs alone were usually insufficient.
The five initial independent native designs address start-relative marked intervals, line layout, reflected phase calibration, optimal palette paths and weighted inversion distances. 5 of 5 written designs passed capture, with 8,370 small native frame comparisons and 1,638 independent range-tree queries on full inputs. This is construction evidence, not agent difficulty evidence.
The manually implemented live report tasks had conventional baseline versus optimized peak read callbacks of partition-key-inversion-meter: 1541/1, incidence-sampler-moments: 15802/1, meter-weighted-centile-deviation: 929/15, layout-lane-free-span-meter: 1550/1.

The role-contaminated sensor issue had 1/4 solves in its original four-seed batch. On its separately admitted corrected issue the four-seed batch currently records 3 solves, 0 finished failures and 0 other endings. A still-running or infrastructure-affected seed cannot establish that a task counts.

Fresh public-policy derivation: 99/106 completed reviews accepted, including editorial corrections; final independent seal: 94/101 completed accepted. Independent proposed/boundary workloads: native reference agreed or met the independent predicate on 530/589; some proposals violate the public input domain, so disagreements require adjudication. Replayed 28 previously successful agent submissions that passed their original tests again; 0 disagreed with their reference on at least one proposed case. One-shot DeepSeek target implementations passed 39/70 actual verifiers. These are distinct measurements, not terminal-agent attempts.

Retrospective screening comparison restricted to 23 exact hashes with both a text difficulty assessment and a blind native solution result, excluding editorial contamination. Each rule selects 11 tasks; ties use a fixed hash and neither uses their own terminal result. Rates below use distinct seed-weight (repeat seed runs averaged). Small and completion-selected, not out-of-sample grader estimates.

|Screen|Observed Qwen finished failures / finished seeds|
|---|---:|
|Uninformed hash ordering|0 / 14|
|Text difficulty|1 / 11|
|Blind implementation failed|1 / 14|

Mutation experiment: 244 public policies evaluated, 41 had an initially surviving error detected by a new workload. 34/37 reviewed strengthened issues passed the extra-domain review. Actual reference and untouched-start admission are checked again before promotion.


The pinned binutils/linker, HarfBuzz/TrueType and ICU routines use a different source of difficulty: the solver must install a native declarative artifact accepted by a real host. Their separate pure models specify the actual semantics. The compiler/shaper and an in-process Python simulation do not share the algorithm for evaluating the artifact.

|Native target|Folders constructed|Passed original admission|Native/reference cases|Caught alternative implementations|Qwen solved / finished (all development versions)|
|---|---:|---:|---:|---:|---:|
|ldpolicy|2|2|75|6|0 / 0|
|fontshape|2|2|420|6|0 / 0|
|icupolicy|2|2|288|6|0 / 0|

Executing individual negative reviews materially changed the diagnosis. Among 27 follow-up whole-task evidence-aware readings of specialist projects, 20 voted pass. 6 originals qualified for a separate multi-evidence specification decision: clean independently transcribed input guard, clean artifact/role check, and fresh whole-project acceptance plus another positive reader or a directly refuted earlier objection. A passed concrete example alone is not such a decision.

|Task|Actual targeted outcomes|What this check decides|
|---|---:|---|
|editor-branch-palindrome-audit|1156|All pairs of binary words up to length four plus repeated sibling spellings are exercised. The independent oracle takes actual suffix strings and compares their spelling, including equal length with different letters.|
|meter-weighted-centile-deviation|5|The installed query gives a NULL centre on both an initially empty channel and one emptied by subsequent moves/deletes. Exact columns/SQLite types and the percentile endpoints were checked under the public callback budget.|
|plugin-table-retention-roots|8|A resident registration is itself a root. A disconnected resident is retained and a disconnected lazy record is not; node-vs-registration reachability and a mutual recursion are checked on eight ELF images.|
|postage-lock-coalitions|257|A negative reviewer predicted one decisive set for a third repeated group member. All three actual counts are zero. The independent reference for additional cases uses combinations and explicitly checks unique groups.|
|receipt-galley-reflow|6|The ticket specifies SQLite TEXT; INTEGER refers to the three arguments. A forced empty line and an overflowing second word give the independently computed TEXT result. Empty frames are also checked by type.|
|switchboard-phase-history|8|A contradictory self-link zeros the report only while it is active. The DFS restores its saved scalar bad counter as well as the changed arrays on every return. The probe removes and reuses the ID and also replaces a weight by a multiple of 1009.|
|tag-order-distance-spectrum|10|A compiled and dynamically loaded extension returns SQLite TEXT for both a nonempty, signed-moment frame and an empty one; the literal return type is checked. The solver sets the STAT_TEXT preprocessor flag when building the shared object.|
|trace-motif-receipts|10|The alleged combination of repeated/reversed/joined nodes is exercised with actual asymmetric texts, zero lengths, repeated variables, different variables and literal/variable overlap. An independently expanded string oracle enforces binding equivalence pairwise.|

The first sed semantic repair was correct on 354 varied documents. An allowed 1,600-line, almost 192 KiB block exposed 22.435 seconds of CPU time against its public 10-second limit. A new buffer algorithm measured 1.856 seconds on exactly that block, matched 360 semantic/scale checks, and adds the timing witness to the actual verifier. Earlier timing-confirmed versions are excluded.

For 29 factor-card revisions, summing the emitted per-plan components or stopping at the first illegal component reproduced the public scorer on 7,092 independent assignments. An initial AST transformation erroneously rewrote a nested function's return in the Maven project; the harness caught it before delivery. The repaired AST visit leaves nested helper bodies untouched. Some second-stage descriptions adopted the reviewer's prose or treated an illustrative size as universal. The publisher excludes debate about a prior review/ticket; I also tried a fresh writer which sees only public code and an example, with a separately executed holdout input guard. These are local measurements, not guarantees against further omissions.

A separate close-name retrieval pass compared the actual procedures of 59 co-selected pairs individually. It classified 0 as near duplicates. Common target/runtime was not taken as proof of equivalence.

A final consistency pass repaired stale installer docstrings and generator return annotations copied onto non-generator score functions. AST rewriting preserved executable arithmetic. We reran the component-vs-score recomposition and whole-project reading: 7/12 completed local decisions passed, with fresh admission required before selection. For the phi/XDR/libtool cases we wrote task-specific wording from the actual cost branches.

|Exact cohort|Task hashes|Agent runs launched|Solves|Finished failures|Other endings|No result receipt yet|
|---|---:|---:|---:|---:|---:|---:|
|exact-native-link|5|10|0|0|0|10|
|exact-native-font-proof|5|10|0|0|0|10|
|native-icu-pair|2|4|0|0|0|4|
|ledger-spec-repair|5|5|0|0|0|5|
|sed-semantic-repair|1|2|0|0|0|2|
|four-clean-sensor|1|4|3|0|0|1|

These late cohorts were dispatched once the specific revised folders had a real admission. A zero denominator means no finished measurement for that cohort before the snapshot.


I also compared three selection rules on the same 450 mechanically admitted versions. Each picked 220 while excluding confirmed mechanism and lineage overlap. The candidate set is the union of score-ranked and completed-spec-only shortlists. Different hashes of the same project are not multiple observations.

|Selection rule|Selected|Completed local spec evidence|Observed Qwen solves / finished on exact selection|Other endings|
|---|---:|---:|---:|---:|
|Uniform deterministic hash|220|159|30 / 30|4|
|Specification-accepted first, hash within tier|220|220|34 / 34|6|
|Difficulty combined with exact specification evidence|220|216|1 / 1|6|

This describes coverage and selection tradeoffs. Attempts did not finish uniformly, and the combined rule uses prior agent outcomes, so this is not a blind estimate of grade or of causal improvement. An original quick failure caused by a false task-author directive is excluded even when it would boost a difficulty-only score.


## 4. Delivery and selection
At this snapshot there are 400 folders in /app/output/tasks; 291 match an admitted post-audit snapshot. Current publisher: hash-specific evidence, program/profile audit, and retrieval-based comparison of core operations. It excludes source-prompt leakage and contested uncorrected versions, then selects a maximum of 400 without a known near-duplicate neighbor. It keeps a valid delivery throughout and prefers independently reviewed or corrected versions when available.

The current mix is flowxml 103, irsql 57, printps 43, sed 40, levels 27, perf 26, xslt 21, pareto 16, irjq 16, proofscale 9, trigger 8, opt 7, windowabi 6, sql 5, indexlog 4, inverse 4, ldpolicy 2, make 2, fontshape 2, icupolicy 2. Selection routes: original-pending 109, projection 50, path-and-doc-reconciliation 36, adjudicated 34, sealed-PASS 31, executable-input-profile 23, mutation-strengthened 23, concordant-exact-reviews 16, repair-text 15, per-assignment-components 10, residual-exhaustive-queries 9, double-pass+profile 9, contract-correction 7, native-contract-audit 6, guarded-component-card 6, verified-minimal-pair 4, component-document-reconciliation 2, independent-semantic-correction 2, sealed-EDIT 2, streaming-buffer-fix 1, measured-linker-correction 1, projection-repair 1, corrected-pilot 1, repair-scenarios 1, repair-program 1. Pair reviewer has resolved 429 candidate pairs; 7 marked overlapping mechanisms by an explicitly keyed or isolated comparison.

Across the full experiment the unmodified agent harness returned 111 solves, 7 finished failures, and 37 other endings. On byte-and-mode-identical currently delivered versions: 12 solves, 0 finished failures, 8 other endings. One version can have a one-seed pilot and a later four-seed cohort; those are separate runs, not five unique seeds. Among 4 complete same-batch four-seed cohorts, 1 had at most two solves. No pending run was classified as a failure. These development runs do not establish a hidden score.


2026-11-27 05:43:27 UTC: the format checker accepted 400 of 400 folders, with none beyond the cap. For each of the 400 folders I recomputed a hash of every relative filename, file mode and file byte and matched the same contents at the official checker’s build path. Every reference passed twice, both untouched starts scored zero, solved regrading scored one, and touching the named paths scored zero. Largest folder: 255,879 bytes; most files in a folder: 17. Environment and timeout limits passed. No selected pair violated a confirmed duplicate or parent/child exclusion. These screens do not prove the hidden judge will consider every pair distinct. Exact delivered-version Qwen receipts at this check: 12 solved, 0 finished wrong/step-capped, 8 other endings. Unfinished attempts are not graded by this report.


## 5. What I would try next
Start the expensive native and certificate families in the first ten minutes, alongside the first easy admission wave. Randomly assign equal numbers of tasks to parent and composed policy, complete four unchanged-harness seeds per exact hash, and stratify the blinded whole-folder spec check on both successes and failures. That would estimate the value of added engineering complexity without confounding it with completion time or which families entered the queue first.

Have the author supply independently runnable input assumptions, a slow model, and at least one scalable certificate or counterexample *before* writing prose. Test candidate algorithms on admissible mutations outside the author generator, not just against their own regression examples. Reject promises with no evidence or a contradictory witness; independently adjudicate false alarms. Keep stricter checks for native ordering, ties, NULL/empty behavior, copied docstrings and fully qualified filenames. Separate by-hash launch and verification receipts should remain part of the selection record.

The late font, linker, ICU and scale families warrant early, randomized four-seed sampling; several had no finished agent attempts before cutoff. Keep enough GPU capacity for these long agents. Use deadline-censored trajectories only to plan compute, never as wrong answers. For an alleged mathematical/program error, ask for an executable witness; for an alleged domain restriction, verify both positive and negative examples with an independently implemented contract; for a purported runtime cap, trace the actual calls rather than a helper's unused optional argument.

