# Internal measurements — 2026-11-27 06:43:14 UTC

These are measured local results, not external grades. Current-version gates use exact package hashes. Completed author responses and distinct derived packaged candidates are in the written column; construction attempts that never reached a package are counted separately for derived arms. Qwen uses all sampled hashes in the first table, with other and open outcomes kept separate. Sampling is purposeful, not random; a finished-only solve rate is heavily biased toward quick tasks while other attempts are still running.

| author / task family | written | packaged | admission pass/checked | integrated spec pass/checked | execution probe pass/checked | admitted + spec pass | Qwen solved/finished | open | other | selected |
|---|---|---|---|---|---|---|---|---|---|---|
| archive | 236 | 236 | 233/234 | 182/230 | 236/236 | 181 | 0/0 | 52 | 85 | 155 |
| bank | 48 | 48 | 48/48 | 24/24 | 48/48 | 24 | 52/52 | 0 | 6 | 0 |
| bridge | 20 | 20 | 20/20 | 20/20 | 20/20 | 20 | 4/4 | 10 | 5 | 17 |
| campaign | 161 | 105 | 105/105 | 105/105 | 105/105 | 105 | 0/0 | 9 | 3 | 1 |
| campaign-long | 13 | 13 | 13/13 | 12/12 | 13/13 | 12 | 0/0 | 18 | 0 | 12 |
| codec | 124 | 74 | 74/74 | 56/56 | 72/74 | 56 | 74/74 | 0 | 0 | 0 |
| compile | 92 | 27 | 27/27 | 10/10 | 26/27 | 10 | 10/10 | 0 | 5 | 4 |
| coupled | 43 | 43 | 42/43 | 11/11 | 43/43 | 11 | 0/0 | 5 | 0 | 9 |
| fast | 117 | 49 | 49/49 | 31/31 | 47/47 | 31 | 29/29 | 0 | 7 | 0 |
| field-codec | 5 | 5 | 5/5 | 3/3 | 5/5 | 3 | 0/0 | 0 | 0 | 0 |
| field-compile | 26 | 26 | 26/26 | 17/17 | 26/26 | 17 | 6/6 | 0 | 1 | 7 |
| field-fast | 31 | 31 | 31/31 | 22/22 | 31/31 | 22 | 0/0 | 0 | 0 | 6 |
| field-inv | 45 | 45 | 45/45 | 22/22 | 45/45 | 22 | 8/8 | 0 | 5 | 1 |
| field-opt | 19 | 19 | 19/19 | 12/12 | 19/19 | 12 | 5/5 | 0 | 5 | 2 |
| field-rpc | 6 | 6 | 6/6 | 6/6 | 6/6 | 6 | 1/1 | 0 | 1 | 4 |
| field-sql | 24 | 24 | 24/24 | 18/18 | 24/24 | 18 | 0/0 | 0 | 1 | 16 |
| fieldbook | 81 | 81 | 81/81 | 25/31 | 81/81 | 25 | 0/0 | 6 | 0 | 13 |
| inv | 121 | 52 | 52/52 | 38/40 | 50/52 | 38 | 68/69 | 1 | 4 | 0 |
| jq | 179 | 6 | 6/6 | 6/6 | 6/6 | 6 | 0/0 | 4 | 1 | 5 |
| manual | 258 | 134 | 129/134 | 93/129 | 0/0 | 91 | 0/2 | 24 | 42 | 10 |
| mathbank | 20 | 20 | 20/20 | 11/11 | 20/20 | 11 | 18/18 | 0 | 0 | 0 |
| opt | 141 | 26 | 26/26 | 10/10 | 25/26 | 10 | 17/17 | 0 | 3 | 0 |
| ps | 129 | 80 | 80/80 | 63/63 | 79/80 | 63 | 1/1 | 10 | 22 | 49 |
| releng | 132 | 0 | 0/0 | 0/0 | 0/0 | 0 | 0/0 | 0 | 0 | 0 |
| repo | 25 | 25 | 25/25 | 19/25 | 25/25 | 19 | 0/0 | 4 | 0 | 18 |
| rpc | 108 | 6 | 6/6 | 2/2 | 6/6 | 2 | 6/6 | 0 | 1 | 0 |
| scan | 108 | 108 | 107/108 | 106/106 | 108/108 | 106 | 1/1 | 6 | 39 | 31 |
| sql | 127 | 28 | 28/28 | 21/21 | 28/28 | 21 | 23/23 | 0 | 1 | 0 |
| sqlvm | 87 | 87 | 87/87 | 66/67 | 87/87 | 66 | 10/10 | 11 | 41 | 32 |
| stress | 9 | 9 | 9/9 | 9/9 | 9/9 | 9 | 1/1 | 9 | 15 | 8 |
| synth | 205 | 111 | 110/111 | 52/52 | 111/111 | 52 | 0/0 | 10 | 20 | 0 |
| xslt | 163 | 26 | 26/26 | 13/13 | 26/26 | 13 | 15/15 | 0 | 5 | 0 |
| TOTAL | 2903 | 1570 | 1559/1568 | 1085/1184 | 1427/1434 | 1082 | 349/352 | 179 | 318 | 400 |

## Construction experiments

- Legacy source assembly (salvaged and separately authored): 363 complete program modules, 258 case modules, 179 harvested intermediate projects.

- Archive differential: 258 native compile attempts, 253 built ELF files, 232 guide + C at current hash.

- Independent extended workflows: 118 written case modules, 89 accepted extensions, 22 rejected attachment attempts.

- CPU-calibrated scale: 113 written workloads, 107 optimized rewrites, 9 accepted timing certificates.

- SQLVM: 438 compile candidates attempted, 308 query built, 87 packaged.

- Native synthesis: 205 source drafts, 205 started pack, 111 packaged.

- Campaign planning: 161 source drafts, 136 started pack, 105 packaged.

- Binary migration: 101 parent projects with at least one side started, 29 both interfaces implemented, 20 packaged.

- New-version maintenance repo: 89 completed feature programs, 49 independent field case programs, 25 packaged.

- Extended operating shifts: 104 baseline studies, 92 withheld or failed constructions, 13 packaged.

- Public-C-derived calibration and scan: 163 completed source/native certificates, 1 unsuccessful conversion observations.

- Operational workflow recovery: 30 acceptable fixed-input corpora, 76 stored rejections.

- Measured fieldbook: 139 archive guide construction attempts, 81 packages, 63 withheld attempts.

- Independent SQL recovery: 228 source/query parent attempts, 30 native SQL author outputs, 250 stored error observations.

## Archive ablations

Source-first cases, rescued functional programs from rejected tickets, and passing full-ticket parents are distinguished. Each native/C/extended edition is a distinct hash. Current gates/selection describe current editions; Qwen includes older snapshots classified from their actual files.

| source method and public material | current packages | admit pass/checked | spec pass/checked | all-version Qwen solved/finished | open | other | selected |
|---|---|---|---|---|---|---|---|
| full-ticket • binary+examples | 0 | 0/0 | 0/0 | 0/0 | 0 | 48 | 0 |
| full-ticket • guide+C | 50 | 50/50 | 44/50 | 0/0 | 0 | 4 | 30 |
| full-ticket • guide+C + second corpus | 45 | 44/45 | 35/45 | 0/0 | 29 | 12 | 28 |
| salvaged-manual • binary+examples | 1 | 1/1 | 0/0 | 0/0 | 0 | 13 | 0 |
| salvaged-manual • guide+C | 59 | 59/59 | 45/59 | 0/0 | 0 | 4 | 43 |
| salvaged-manual • guide+C + second corpus | 30 | 30/30 | 26/30 | 0/0 | 23 | 4 | 24 |
| split-authored • binary+examples | 3 | 3/3 | 0/0 | 0/0 | 0 | 0 | 0 |
| split-authored • guide+C | 34 | 32/32 | 24/32 | 0/0 | 0 | 0 | 23 |
| split-authored • guide+C + second corpus | 14 | 14/14 | 8/14 | 0/0 | 0 | 0 | 7 |

## Exact delivered versions

| family | selected | exact admit | spec pass | spec reject | execution probe pass | Qwen solved/finished | open | other |
|---|---|---|---|---|---|---|---|---|
| archive | 155 | 155 | 155 | 0 | 155 | 0/0 | 45 | 20 |
| bridge | 17 | 17 | 17 | 0 | 17 | 1/1 | 8 | 4 |
| campaign | 1 | 1 | 1 | 0 | 1 | 0/0 | 0 | 0 |
| campaign-long | 12 | 12 | 12 | 0 | 12 | 0/0 | 18 | 0 |
| compile | 4 | 4 | 4 | 0 | 4 | 0/0 | 0 | 2 |
| coupled | 9 | 9 | 9 | 0 | 9 | 0/0 | 4 | 0 |
| field-compile | 7 | 7 | 7 | 0 | 7 | 0/0 | 0 | 0 |
| field-fast | 6 | 6 | 6 | 0 | 6 | 0/0 | 0 | 0 |
| field-inv | 1 | 1 | 1 | 0 | 1 | 0/0 | 0 | 0 |
| field-opt | 2 | 2 | 2 | 0 | 2 | 0/0 | 0 | 0 |
| field-rpc | 4 | 4 | 4 | 0 | 4 | 0/0 | 0 | 0 |
| field-sql | 16 | 16 | 16 | 0 | 16 | 0/0 | 0 | 0 |
| fieldbook | 13 | 13 | 13 | 0 | 13 | 0/0 | 2 | 0 |
| jq | 5 | 5 | 5 | 0 | 5 | 0/0 | 4 | 0 |
| manual | 10 | 10 | 10 | 0 | 0 | 0/0 | 0 | 0 |
| ps | 49 | 49 | 49 | 0 | 49 | 0/0 | 9 | 14 |
| repo | 18 | 18 | 18 | 0 | 18 | 0/0 | 1 | 0 |
| scan | 31 | 31 | 31 | 0 | 31 | 0/0 | 0 | 2 |
| sqlvm | 32 | 32 | 32 | 0 | 32 | 0/0 | 6 | 13 |
| stress | 8 | 8 | 8 | 0 | 8 | 1/1 | 7 | 11 |

400 folders; 400 have a matching official admission, 400 a positive integrated specification review, 0 a matching negative review, and 390 a successful execution-probe receipt. 76 final versions sampled; 2 with at least one finished attempt. Qwen: 2 solved, 0 finished failures, 104 open, 66 other. 0 final versions already have two completed failures; 0 have at least three solves. 0 duplicated (task,hash,seed) entries among all local launches.

## Proxy and audit checks

Blind means one independent DeepSeek response, replayed in the task image. It is not an official attempt and cannot interact with an archived utility. Matched against Qwen only for the same exact task hashes:

| one-shot result | family | Qwen solved/finished | open | other |
|---|---|---|---|---|
| fail | others | 16/18 | 27 | 70 |
| pass | others | 81/82 | 0 | 15 |

- qa: 298 pass, 61 reject.

- confirm: 50 pass, 6 reject.

- spec2: 67 pass, 63 reject.

- audit2: 569 pass, 42 reject.

- portqa: 198 pass, 59 reject.

- crossqa: 412 pass, 87 reject.

- demorun: 472 pass, 4 reject.

- aged: 90 pass.

- resolution: 54 ?, 81 code, 163 overturn, 80 prose.

- blind: 171 fail, 12 invalid, 149 pass.

- near: 769 distinct, 15 same core.

- near2: 599 distinct, 83 same core.

- nearq: 291 distinct, 4 same core.

- rank: 553 real branch-coverage records.

- Learner differential: 224/259 extractable implementations replayed the original verifier; 223 have usable fresh-input trials; 2 current programs received a validated learner-separating input.
