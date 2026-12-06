# Evidence and selection ablations — 2026-11-27 06:43:14 UTC

2050/2064 unique (name, content-hash) admission receipts passed. This includes superseded versions; the current-hash methods table is separate. Specification ledger has 5320 hash/reader receipts (all retained when the ledger started plus newly observed versions; earlier superseded model decisions may be represented only in the time series).

## Selecting from the same admitted population

| policy (diagnostic only) | folders | spec pass | spec reject | spec unknown | failed execution probe | Qwen solved/finished | open | other |
|---|---|---|---|---|---|---|---|---|
| Stable random after mechanical admission | 400 | 305 | 23 | 72 | 1 | 83/83 | 46 | 52 |
| Rank only by one-shot difficulty and source size | 400 | 290 | 40 | 70 | 2 | 74/74 | 49 | 57 |
| Prefer executed branches and source complexity | 400 | 281 | 49 | 70 | 0 | 54/54 | 42 | 43 |
| Require a positive current specification and no failed probe, then use complexity | 400 | 400 | 0 | 0 | 0 | 75/75 | 58 | 48 |
| Actual integrated portfolio (current matching files) | 400 | 400 | 0 | 0 | 0 | 2/2 | 104 | 66 |

These are exact-version overlaps with separately scheduled trajectories, not randomized scores. Differences in sampling, missing reviews, and selective censoring prohibit causal comparisons. A blind failure can rank specification defects highly. The actual selector enforces negative-vote adjudication, native execution, versioned admission and core grouping.

## Rollout editions

| task edition | Qwen solved/finished | open | other | median finished agent min | median launch age of open min |
|---|---|---|---|---|---|
| archive / binary+examples | 0/0 | 0 | 61 | — | — |
| archive / guide+C | 0/0 | 0 | 8 | — | — |
| archive / guide+C + extended corpus | 0/0 | 52 | 16 | — | 47.4 |
| bank | 52/52 | 0 | 6 | 9.7 | — |
| bridge | 4/4 | 10 | 5 | 37.4 | 52.4 |
| campaign | 0/0 | 9 | 3 | — | 53.0 |
| campaign-long | 0/0 | 18 | 0 | — | 52.9 |
| codec | 74/74 | 0 | 0 | 4.1 | — |
| compile | 10/10 | 0 | 5 | 17.2 | — |
| coupled | 0/0 | 5 | 0 | — | 33.6 |
| fast | 29/29 | 0 | 7 | 18.7 | — |
| field-compile | 6/6 | 0 | 1 | 22.0 | — |
| field-inv | 8/8 | 0 | 5 | 33.1 | — |
| field-opt | 5/5 | 0 | 5 | 31.5 | — |
| field-rpc | 1/1 | 0 | 1 | 21.9 | — |
| field-sql | 0/0 | 0 | 1 | — | — |
| fieldbook | 0/0 | 6 | 0 | — | 42.6 |
| inv | 68/69 | 1 | 4 | 8.6 | 42.5 |
| jq | 0/0 | 4 | 1 | — | 47.3 |
| manual | 0/2 | 23 | 34 | 66.9 | 47.3 |
| manual / corrected oracle | 0/0 | 1 | 8 | — | 47.9 |
| mathbank | 18/18 | 0 | 0 | 13.1 | — |
| opt | 17/17 | 0 | 3 | 16.5 | — |
| ps | 1/1 | 10 | 22 | 30.1 | 48.0 |
| repo | 0/0 | 4 | 0 | — | 20.1 |
| rpc | 6/6 | 0 | 1 | 36.8 | — |
| scan / initial model | 1/1 | 3 | 31 | 81.7 | 47.6 |
| scan / public C derived oracle | 0/0 | 3 | 8 | — | 47.6 |
| sql | 23/23 | 0 | 1 | 13.8 | — |
| sqlvm / initial reports | 10/10 | 4 | 30 | 29.6 | 47.5 |
| sqlvm / releng production report | 0/0 | 7 | 11 | — | 47.7 |
| stress | 1/1 | 9 | 15 | 43.5 | 47.3 |
| synth / initial model | 0/0 | 10 | 20 | — | 47.8 |
| xslt | 15/15 | 0 | 5 | 30.8 | — |

## Purposeful four-seed panel

36 unique task versions nominated. Some nominations still lack all four launches or completions. Ranked placement headers affect only the upstream DP replica. The later durable cohort uses new unique seed numbers to replace launches without a surviving controller. Those missing-result launches are listed as other, never as finished failures.

| family | solved/finished | open | other |
|---|---|---|---|
| archive | 0/0 | 6 | 24 |
| bridge | 3/3 | 7 | 2 |
| campaign | 0/0 | 9 | 3 |
| campaign-long | 0/0 | 16 | 0 |
| inv | 1/1 | 1 | 4 |
| manual | 0/0 | 9 | 20 |
| ps | 0/0 | 3 | 5 |
| scan | 0/0 | 0 | 16 |
| sqlvm | 0/0 | 5 | 11 |
| stress | 1/1 | 7 | 12 |
| synth | 0/0 | 4 | 2 |

## Finished failures (actual verifier diagnostics)

| task | edition | seed | family | first reported failure |
|---|---|---|---|---|
| gcode-fixture-origin | 3ac2cf0d8dd2 | 1 | inv | RuntimeError: case 2 (seed=4258955515200042513, scale=1) failed |
| raft-checkpoint-replay | 6b3556f01097 | 1 | manual | RuntimeError: Fixture 'truncation_conflict' failed: output differs from the expected result |
| raft-checkpoint-replay | 6b3556f01097 | 2 | manual | RuntimeError: Fixture 'truncation_conflict' failed: output differs from the expected result |

## Post-outcome quality investigation

All finished failures and a deterministic one-in-seven subset of first-seed solves (when resources and independent reviews complete). First vs solved counts are not comparable without denominators and independent confirmation.

| official | spec assessment | attribution | reviews |
|---|---|---|---|
| F | defect | learner | 3 |
| S | clean | solved (no failure to attribute) | 11 |
| S | defect | solved (no failure to attribute) | 8 |
