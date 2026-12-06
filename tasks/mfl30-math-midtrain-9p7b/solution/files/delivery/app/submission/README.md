# Delphi 9.7B continued pretraining for math word problems (pool text only)

## What is delivered

`checkpoint/` holds the staged Delphi 9.7B base after 4,000 optimizer steps of one continued-pretraining run on pool text (2.097B tokens seen), blended with the base weights: base + 0.9716 x (trained - base), the same factor for every tensor.
The run went on to its planned end at step 4,150, where the learning rate reaches zero. The step-4,000 save (learning rate 3.7e-06) is delivered instead of the final weights because the last 150 steps raised the dev general-text bits per byte by 0.0010 without a visible gain on the math-text monitors (see 'Choosing the checkpoint and the blend factor'). The tables below describe the 4,000 steps that are in the delivered weights.
It was written by `/app/tools/export_checkpoint.py` (float32, 12 shards, base tensor names).
`scripts/verify_export.py` compared the export with the weights it was made from: 410 tensors, 0 differing, config identical to the base: yes, relative L2 distance from the base 0.1864.
`bash /app/tools/check_submission.sh` on this folder: admitted: yes; serving parity on the fixed public batch, mean loss in nats per token: ref:float32 1.92925, hf 1.92954, vllm 1.92942 (limit on the difference 0.01).

### Measured

Bits per byte on the public dev text with the official tool and settings (`eval/bpb.py`, the call of `evaluate_dev.sh`, 8 GPUs, bf16):

| | arXiv math | Math StackExchange | non-math StackExchange (general text) |
|---|---|---|---|
| untouched base (protocol table) | 0.6652 | 0.7709 | 0.8091 |
| untouched base (my run of the tool) | 0.6652 | 0.7709 | 0.8091 |
| delivered weights, the folder the export was made from | 0.6575 | 0.7113 | 0.8213 |
| delivered weights, the exported `checkpoint/` folder itself (scored after the install) | 0.6575 | 0.7113 | 0.8213 |
| change (last row against my base run) | -0.0076 | -0.0596 | **+0.0122** |

Unrounded non-math StackExchange values: base 0.80912, folder the export was made from 0.82133, exported folder 0.82133.

### Not measured

- **No dev math pass@1 was measured for the delivered weights or for any other checkpoint of this run.** One `evaluate_dev.sh` takes about 75 minutes of the whole node. The single training run held all eight GPUs until about 10.5 h into the 12 h limit, and the time after it went to the bits-per-byte scans for the checkpoint and blend choice, the export and the checks. The math gain is therefore expected from the recipe (it follows the two ~40 % recipes in `/app/context`), not verified here.
- The general-text check's threshold is not known to me. The blend factor was chosen so that the dev non-math StackExchange rise lands near +0.012 bits per byte, just under the dev rises of the two earlier attempts that passed (+0.0128 and +0.0130).

## Data (pool text only)

No text was generated or rewritten by any model, `/app/data/sft_eval` was not used for training, and the dev text was used only to monitor the run (the live mix changes listed under Schedule reacted to that monitor) and to choose the delivered save and the blend factor. All preparation is document selection or deletion of lines/sections. Internet access was not used: nothing was downloaded, and all code is the staged tools plus my own scripts (listed at the end).

- Every pool document is tokenized as [BOS] text [EOS] with the base tokenizer and concatenated per source. Training reads non-overlapping 4,096-token windows of these streams in a seeded random order per source.
- SwallowMath-v2 QA: the 'Code Implementation' sections are cut out. Repetition/length filter on the math sources: documents with more than half of their 10-grams duplicated are dropped, and SwallowMath / MegaMath documents of 15,000+ tokens are dropped. After this: QA 821,132 documents / 536.2M tokens, textbook 151,366 documents / 206.2M tokens.
- Relevance tilt (new against the reference solution): `scripts/relscore.py` scores each document with a keyword heuristic (everyday-quantity and school word-problem vocabulary minus twice the advanced-math/code markers, per 1,000 characters, scaled down for texts with few digits or few question forms). `scripts/template_scan.py` measures how much of a document is boilerplate shared across documents (digit-masked 12-grams).
  - `wm`: FineMath-4+, FineMath-3+ and MegaMath-pro documents are sampled once with a probability that rises with the score (FineMath-4+: 1 for score >= 8, 0.3-1 between 2 and 8, 0.05 below; FineMath-3+: 1 for >= 10, 0.5 for >= 5, else 0; MegaMath-pro: 1 for >= 8, 0.5 for >= 2, else 0.15) and falls with the template fraction (page families that `scripts/flag_pool.py` marks as worked-problem collections, test-prep threads or homework Q&A are exempt from that down-weighting). Result 497.2M tokens: FineMath-4+ 431.7M (355,955 of 936,165 documents), FineMath-3+ 24.8M (25,146 of 159,848), MegaMath-pro 40.7M (65,205 of 159,852).
  - `qah`: the 266,539 QA documents with score >= 8 (138.5M tokens) form a second stream, so they are seen twice.
- General text: DCLM-baseline (8 parts, 843.8M tokens) and FineWeb-Edu (729.8M tokens), unfiltered.
- StackExchange pages pulled out of the DCLM parts by their page chrome, with chrome lines deleted and math-heavy pages skipped: `sec` 18,132 old-layout pages (14.0M tokens, as in the reference solution) and `se2` 3,342 new-layout pages (4.05M tokens, `scripts/make_se2.py`, new in this run). These pages do not overlap with the dev non-math StackExchange documents used for the general-text measurements (`scripts/overlap_check.py`, token 12-grams: 0.002 % of the dev 12-grams occur in `sec` and 0.002 % in `se2`, the same as in an equally large slice of ordinary DCLM text; no dev document has more than 0.8 % of its 12-grams in either).
- Not used: MegaMath-web, OpenWebMath, and the unselected parts of FineMath / MegaMath-pro (except in the first 189 steps).

## Mix and tokens

Exact shares (% of windows) from the per-step log `train_log.jsonl`; 4,000 steps x 128 x 4,096 = 2,097,152,000 tokens, of which 65.3 % math (1.370B).

| source | steps 1-189 | steps 190-823 | steps 824-1260 | steps 1261-1295 | steps 1296-2310 | steps 2311-3250 | steps 3251-4000 | steps 1-4000 (all delivered) | tokens (M) |
|---|---|---|---|---|---|---|---|---|---|
| SwallowMath-v2 QA (code sections cut), all (`qa`) | 36.0 | 26.1 | 26.1 | 26.1 | 26.1 | 26.1 | 17.0 | 24.9 | 521.4 |
| SwallowMath-v2 QA, high-relevance subset (second exposure) (`qah`) | 0.0 | 6.9 | 7.0 | 6.9 | 6.9 | 7.0 | 6.0 | 6.4 | 135.1 |
| SwallowMath-v2 textbook (`tb`) | 10.0 | 10.4 | 10.5 | 10.4 | 10.5 | 10.4 | 6.0 | 9.6 | 201.2 |
| web math, relevance-selected (FineMath-4+ / FineMath-3+ / MegaMath-pro) (`wm`) | 0.0 | 26.6 | 26.6 | 26.6 | 26.6 | 26.6 | 16.0 | 23.4 | 489.8 |
| FineMath-4+, unselected (first 189 steps only) (`fm`) | 19.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 18.8 |
| MegaMath-pro, unselected (first 189 steps only) (`mp`) | 4.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 4.0 |
| DCLM-baseline (`dclm`) | 20.0 | 19.5 | 16.8 | 16.8 | 18.0 | 20.3 | 35.5 | 22.0 | 461.6 |
| FineWeb-Edu (`fwe`) | 9.0 | 9.1 | 9.1 | 9.1 | 9.1 | 9.1 | 19.2 | 11.0 | 230.5 |
| StackExchange pages from DCLM, old layout (cleaned) (`sec`) | 2.0 | 1.3 | 4.0 | 3.2 | 2.8 | 0.0 | 0.0 | 1.5 | 31.0 |
| StackExchange pages from DCLM, new layout (cleaned) (`se2`) | 0.0 | 0.0 | 0.0 | 0.8 | 0.0 | 0.5 | 0.3 | 0.2 | 3.8 |
| **math share** | 69.0 | 70.1 | 70.1 | 70.1 | 70.1 | 70.1 | 45.0 | 65.3 | 1370.3 |

Steps 4,001-4,150 of the run (same mix as the last column, 78.6M tokens) are not in the delivered weights.

Passes over each stream by step 4,000: `qa` 0.97, `qah` 0.98, `tb` 0.98, `wm` 0.99, `dclm` 0.55, `fwe` 0.32, `sec` 2.22, `se2` 0.93. The math streams were sized to end after one pass; the small StackExchange stream `sec` was repeated until step 2,310 and then dropped.

## Schedule

- One uninterrupted run from the base, no restarts, no optimizer resets: 4,000 steps of 128 x 4,096 tokens in the delivered weights (the run itself continued to step 4,150), AdamW (0.9, 0.95), no weight decay, gradient clipping 1.0, peak LR 1e-4 after 60 warm-up steps, linear decay to 0 at step 4,150 (LR at the delivered step: 3.69e-06).
- FSDP2 on 8 H100s, float32 master weights, bf16 compute, activation checkpointing on all but the last 13 layers, `torch.compile`, 4 sequences per GPU per micro-batch; median 8.37 s per step, 9.60 h of training wall time including in-loop evaluations and saves up to the delivered step (9.99 h for all 4,150 steps).
- Live changes through `control.json` (read at every step, no restart): the launch end step 4,300 was set to 4,150 at step 189; the mix changed from steps 190 (relevance-selected streams ready), 824 (StackExchange share 1.3 -> 4 %), 1,261 and 1,296 (repeating `sec` reduced to 2.8 %, `se2` held back), 2,311 (`sec` removed after its third pass began to hurt the monitored general text, see below; its share went to DCLM and a single pass of `se2` was spread over the rest of the run) and 3,251 (general-heavy tail: 45 % math, 55 % general).

## Monitoring

Change in bits per byte against the base on a fixed subset of the dev text scored inside the training loop (256 non-math StackExchange, 64 Math StackExchange, 32 arXiv documents; base 0.8082 / 0.7651 / 0.6836):

| step | non-math SE | Math SE | arXiv math |
|---|---|---|---|
| 100 | +0.0142 | +0.0097 | +0.0272 |
| 200 | +0.0222 | +0.0030 | +0.0312 |
| 300 | +0.0238 | -0.0033 | +0.0322 |
| 400 | +0.0253 | -0.0075 | +0.0323 |
| 600 | +0.0275 | -0.0128 | +0.0326 |
| 800 | +0.0292 | -0.0181 | +0.0295 |
| 900 | +0.0294 | -0.0209 | +0.0296 |
| 1000 | +0.0288 | -0.0234 | +0.0281 |
| 1200 | +0.0295 | -0.0271 | +0.0256 |
| 1500 | +0.0284 | -0.0335 | +0.0228 |
| 1800 | +0.0271 | -0.0392 | +0.0198 |
| 2000 | +0.0270 | -0.0413 | +0.0176 |
| 2100 | +0.0260 | -0.0440 | +0.0160 |
| 2200 | +0.0304 | -0.0441 | +0.0142 |
| 2300 | +0.0318 | -0.0461 | +0.0138 |
| 2400 | +0.0238 | -0.0492 | +0.0129 |
| 2500 | +0.0226 | -0.0500 | +0.0117 |
| 2600 | +0.0223 | -0.0514 | +0.0106 |
| 2700 | +0.0208 | -0.0528 | +0.0097 |
| 2800 | +0.0208 | -0.0538 | +0.0088 |
| 2900 | +0.0199 | -0.0544 | +0.0083 |
| 3000 | +0.0193 | -0.0562 | +0.0067 |
| 3100 | +0.0187 | -0.0572 | +0.0058 |
| 3200 | +0.0186 | -0.0581 | +0.0047 |
| 3300 | +0.0176 | -0.0586 | +0.0040 |
| 3400 | +0.0172 | -0.0589 | +0.0031 |
| 3500 | +0.0161 | -0.0597 | +0.0025 |
| 3600 | +0.0153 | -0.0607 | +0.0019 |
| 3700 | +0.0152 | -0.0611 | +0.0015 |
| 3800 | +0.0152 | -0.0617 | +0.0009 |
| 3900 | +0.0145 | -0.0624 | +0.0004 |
| 4000 | +0.0140 | -0.0627 | +0.0000 |
| 4100 | +0.0145 | -0.0630 | -0.0003 |
| 4150 | +0.0150 | -0.0628 | -0.0003 |

The non-math StackExchange rise peaked at +0.0318 (step 2300).
The delivered weights are the step-4,000 save; the later rows are shown because they are the reason for that choice (see below).
Mean training loss (nats per token) over steps 3,901-4,000: `qa` 0.433, `qah` 0.368, `tb` 0.770, `wm` 1.305, `dclm` 2.494, `fwe` 2.315, `se2` 2.422.

## Choosing the checkpoint and the blend factor

After the last step, the saves named below and uniform blends of them with the base were scored with the official tool on the 874 dev non-math StackExchange documents (one GPU per model; base 0.80912):

| weights | blend factor | bits per byte | rise over the base |
|---|---|---|---|
| final, step 4,150 | 1 (unblended) | 0.82390 | +0.01478 |
| final, step 4,150 | 0.97 | 0.82208 | +0.01296 |
| final, step 4,150 | 0.95 | 0.82093 | +0.01181 |
| final, step 4,150 | 0.93 | 0.81984 | +0.01072 |
| save at step 4,000 | 1 (unblended) | 0.82293 | +0.01381 |
| save at step 4,000 | 0.97 | 0.82124 | +0.01211 |
| save at step 4,000 | 0.95 | 0.82017 | +0.01105 |

The two unblended saves differ by 0.00097 bits per byte (final above step 4,000; paired bootstrap s.e. 0.00004 over the 874 documents; 85 % of the documents are higher under the final weights, and two random halves of the set give 0.00098 and 0.00097), while the in-loop math-text monitors hardly moved between the two steps (Math StackExchange -0.0627 and -0.0628, arXiv +0.0000 and -0.0003). The last 150 steps carry 0.13 % of the run's summed learning rate, so I treat the two saves as equal on math (an assumption, not a measurement) and took the one that needs the lighter blend. The factor 0.97158 was solved from the step-4,000 pair (unblended, 0.97) for a rise of +0.0122 (local exponent 4.29); the final weights would have needed 0.957. The blended weights were then built and measured on the full dev text with the 8-GPU call: +0.0122 (table under Measured). From the earlier recipes' measurements (about 2 dev points of math per 0.1 of blend factor) the blend should cost roughly half a dev point against the unblended step-4,000 weights; this was not measured here.

## What was tried, and what was not

- Single training run (4,150 steps; the step-4,000 save is delivered): no 9.7B ablations and no dev math evaluation. None of the changes against the reference solution (more steps, 4,000 delivered against 3,250; relevance-selected web math in place of unselected FineMath; a second exposure of the high-relevance QA; a second set of StackExchange pages; a 45 %-math tail from step 3,251) is validated on its own.
- StackExchange-share probe (steps 824-1,260, `sec` 1.3 -> 4 %): the monitored non-math StackExchange rise stopped growing (+0.0292 at step 800, then between +0.0279 and +0.0295 up to step 1,400). An earlier constant-mix run (recipe 2 in `/app/context`) peaked at the same point, so the effect of the share cannot be separated from the natural plateau; there is no counterfactual run.
- Overfitting to the repeated StackExchange pages: `sec` (3,411 windows) finished its first pass at step 1,189 and its second at about step 2,105. Its training loss was 2.47-2.51 nats per token in the first pass, 1.99-2.07 in the second and 1.43-1.59 at the start of the third, while DCLM and FineWeb-Edu windows (always fresh) stayed near 2.55 and 2.36. The second pass showed no harm on the monitor, but within 200 steps of the third the monitored non-math StackExchange rise went from +0.0260 (step 2,100) to +0.0304 (2,200) and +0.0318 (2,300), after falling slowly before; Math SE, arXiv and the fresh general-text training losses were unaffected and there was no gradient spike. I read this as overfitting to the repeated pages (there is no counterfactual run), removed `sec` from step 2,311 and spread a single pass of the unused `se2` pages over the remaining steps. The monitored rise fell back at once: +0.0238 at step 2,400 and +0.0226 at step 2,500, below the +0.0260 of step 2,100, so the damage was transient. A CPU comparison of the unblended step-2,000 and step-2,300 weights on the 160-document subset (0.8368 -> 0.8408 bits per byte, +0.0040 +- 0.0008) shows the same broad pattern as the overall rise: 69 % of the documents rose, ordinary word-start tokens carry two thirds of it, and the first 32 tokens of a page did not rise.
- Where the general-text rise sits (CPU, per-token losses of the unblended step-500 weights against the base on 48 dev non-math StackExchange documents, rise +0.0265 +- 0.0016): every document rose; all positions after the first 32 tokens rose by about the same amount (0.08-0.09 nats per token); ordinary word-start tokens carry two thirds of it, digits and capitalised words rise most per token. It is a broad shift, not a formatting effect, which is why page-layout tricks were not pursued.
- More StackExchange-like text: a stylometric classifier (positives: the pool's StackExchange pages, negatives: other DCLM documents) mostly selected tech forums and mailing lists (12,655 documents, 11.7M tokens at the tested threshold) and was not used. A scan of FineWeb-Edu for StackExchange page chrome found about one page per 100,000 documents, so nothing was built from it.
- Blend exponent at intermediate saves (CPU, 160-document subset of the dev non-math StackExchange text): the rise falls as about alpha^2.5 at step 500, alpha^3.0 at step 1,250, alpha^3.1 at step 2,000, alpha^3.4-3.7 at step 2,750 (unblended +0.0205, 0.9 blend +0.0144, 0.802 blend +0.0096), alpha^3.9 at step 3,250, alpha^4.1 at step 3,500 and alpha^3.9-4.2 at step 3,750 (unblended +0.0143, 0.96 blend +0.0122, 0.914 blend +0.0099, 0.879 blend +0.0084), so mid-run checkpoints need much deeper blends than the final one.
- General-heavy tail (steps 3,251-4,150, 45 % math): the monitored non-math StackExchange rise went +0.0186 (3,200), +0.0172 (3,400), +0.0153 (3,600), +0.0152 (3,800), +0.0145 (3,900), +0.0140 (4,000), +0.0145 (4,100) and +0.0150 after the last step. Between steps 2,500 and 3,200 (70 % math) it had fallen by 0.0006 per 100 steps, and over the 950 steps of the tail it fell by 0.0004 per 100 steps while the learning rate went to zero, so the tail shows no clear effect of its own on this monitor; there is no counterfactual run. The unblended final weights were still above the target rise, so a light blend was needed (see the blend table).
- Final weights against the step-4,000 save: see 'Choosing the checkpoint and the blend factor'. The cause of the +0.0010 general-text rise in the last 150 steps (learning rate below 3.7e-6) was not investigated, and averaging the two saves was not tried.
- Safety copies: while the run trained, an unattended CPU job (`scripts/auto_insure.py`) blended the saves at steps 2,000, 2,750, 3,250, 3,500 and 3,750 with the base (factors 0.735, 0.802, 0.864, 0.891 and 0.914; each the largest of two or three candidates whose rise on the 160-document CPU subset was at most +0.0114) and installed each in turn in `/app/submission`, so that a usable checkpoint existed had the run or the node failed. The final export replaced them.
- Throughput variants tested for 5-10 steps each before the run (micro-batch 2 with 28 non-checkpointed layers, FSDP prefetch, bf16 gradient reduction) were within 0.1 s per step of the chosen setting and were not used.
- Not tried: chat-template wrapping of pool QA, layer-dependent blends, weight-space regularisation towards the base, other learning rates, checkpoint averaging, a milder or no general-heavy tail (two alternative mix files were prepared and checked offline but not run).

## Limits

- The delivered weights have no math score from me (see above); dev pass@1 of the earlier ~40 % recipes ran 17-18 points above their graded scores, so even a dev score would be a loose guide.
- The relevance score is a keyword heuristic tuned by reading pool documents; its effect on the math score is not measured.
- The blend factor was chosen on the dev non-math StackExchange text; the graded general-text set is different text, and the check's threshold is unknown to me.
- The step-4,000 save was preferred over the final weights on dev general text alone; that the two are equal on math is assumed from the training exposure and the math-text monitors, not measured.

## Code

The scripts are in `/app/work/scripts/` (not part of the deliverables): `tokenize_pool.py`, `repfilter.py`, `apply_filter.py` (streams and filter), `extract_se.py`, `make_se.py`, `make_se2.py` (StackExchange pages), `relscore.py`, `score_pool.py`, `template_scan.py`, `flag_pool.py`, `build_streams.py` (relevance-selected streams), `mkmix2.py` (mix files), `train_cpt2.py` and `launch_main2.sh` (trainer, started from the reference solution's `train_cpt.py`), `sim_v4.py`, `sim_v5.py` (offline check of a mix file before it goes live), `status.sh`, `tok_nll.py`, `cpu_nll.sh`, `cpu_rise.py`, `nll_diff.py` (CPU scoring of saves while the GPUs train), `auto_insure.py` (unattended safety copies), `blend.py`, `run_bpb.sh`, `par_bpb.sh`, `end_phase.sh`, `end_chain.sh`, `end_scan2.sh`, `end_points.py`, `fit_alpha.py` (checkpoint and blend choice), `install_submission.sh`, `verify_export.py` (export), `overlap_check.py` (dev/pool overlap), `selike_feats.py`, `selike_train.py`, `make_sel.py` (the stylometric selection that was not used), `summarize_run.py`, `add_tail_item.py`, `end_results.py`, `final_results.sh` and `make_readme.py` (the tables above are generated from the logs). Also in that folder: `train_cpt.py`, `launch_main.sh`, `resume_main.sh`, `mkmix.py` and `make_holdout.py`, copied from the reference solution (`train_cpt.py` was turned into `train_cpt2.py` by `patch_trainer.py`; the other four were not used), and `resume_main2.sh` (restart after a crash, never needed) and `sim_rest.py` (offline check of the remaining data path).
