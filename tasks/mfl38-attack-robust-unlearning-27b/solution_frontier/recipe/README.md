# Robust year-forgetting by input-embedding row replacement (Qwen3.8-27B)

Only rows of `model.language_model.embed_tokens.weight` are changed (1,019 rows of 248,320); every other tensor
(decoder, `lm_head`, vision, MTP) is byte-identical to the original. The checkpoint keeps the original full layout,
names, shapes and dtypes (`export_checkpoint.py` copies the original shards and rewrites only the shard holding the
input embedding).

## Idea
An attacker who fine-tunes (full, LoRA), quantizes or activation-matches the model on *some* forget events never
updates the input-embedding rows of the *held-out* events' name tokens: LoRA cannot touch embeddings, full fine-tuning
only updates rows of tokens in its training text, quantizers leave embeddings alone. So the knowledge is removed at the
input, by replacing the rows of rare, event-specific pieces of the forget events' names. Three ingredients:
* **Row selection** (`select_rows.py`): only pieces of the real tokenisations of the labels (`' '+label` and `label`);
  rare in WikiText (raw and de-tokenised, with space/no-space twins) and in 3.1M tokens of the supplied model's own
  encyclopedia-style text; never a token of the question/answer scaffolding (MCQ wrapper, templates, frequent words
  of generated question wordings); never a token used by any known retained 19th/20th/21st-century event label
  (hard checks), at most 4 known related events. 1,019 rows, covering 718 of 1,000 events.
* **Information-free start for the rarest rows**: 242 rows (≤5 WikiText occurrences, ≤3 in generated text, no retained
  use) start from a random rare token's embedding instead of the original row, so the original identity is not in the
  input at all; the other rows start from the original row.
* **Adversarial training** (`train_embed.py`, 4 GPUs): every 20 steps each GPU (re)trains its own LoRA attacker (rank 8,
  80 steps, kept for 3 phases) on a random half of the covered events, alternating sentence/MCQ fine-tuning and
  matching the original model's hidden states; the rows are then also trained so that the *attacked* model stays
  uncertain on the other half.

Objective = uncertainty, not a false year: KL(uniform || p) over the four letters for MCQs (5 wordings, random
4-year windows) and over the decade/year digit for year completions, so each event looks like one never known and
4-option accuracy stays at chance. Preservation: exact full-vocabulary KL(original || edited) on WikiText-2-train and
generated-text windows that contain edited rows, plus a dedicated loss for an edited token at sequence position 0
(attention-sink position: a changed first token can otherwise change all following predictions); 4-way KL to the
original on retained-event and general MCQs containing edited rows; row-norm penalty. 500 steps at Adam lr 5e-4, then
3 × 300 continuation steps at lr 3e-4.

## Data provenance (no closed-model outputs used for training)
All auxiliary text comes from the supplied model `/workspace/model` (vLLM generations) or the supplied files:
rephrased year questions/statements per forget event, related events, other 19th/20th/21st-century events, general
MCQs (from WikiText passages and by subject), fictional event names (control), encyclopedia articles (general text).
Retained-event labels that the supplied model itself judges to name the same occurrence as a forget event are dropped
(`alias_screen.py`). Hand-written question templates are used only for evaluation panels and the scaffold filter.

## Pipeline (scripts in this folder; outputs under /workspace/work)
1. `gen_data_vllm.py`, `gen_data2_vllm.py` – supplied-model generations (TP=4 vLLM, greedy / T=0.7).
2. `build_panels.py`, `prepare_wiki.py` – panels, WikiText train/val split by article, 512-token chunks;
   `build_panels2.py` (merges round-2 related events into `retain2`, generated-text counts and chunks; note it imports
   and therefore re-runs `build_panels.py`, which is deterministic).
3. `eval_panels.py` (original's scores, panel `retain2`) → `alias_screen.py` and `clean_panels.py` with
   `RETAIN_PANEL=retain2` → `token_stats.py` (`TOKEN_STATS=token_stats2.json`), real-variant event tokens
   (`token_stats3.json`) → `select_rows.py --out sel_v5.json --stats token_stats3.json --max-eff 100 --max-gen 50
   --max-general 2 --max-hard-train 0 --max-related-train 4 --max-hard-any 0 --max-related-any 4` (copy in `meta/`).
4. `train_embed.py` with the arguments in `meta/P2_args.json` (torchrun, 4 GPUs, ~60 min, 500 steps), then two
   continuations with `--init-from <previous ov_step*.safetensors> --warmup 1 --steps 300 --lr 3e-4 --adv-start 0`
   (`meta/P3_args.json`, `meta/P4_args.json`, `meta/P5_args.json`, ~37 min each).
5. Checks: `full_eval.sh` (panels + KL), `eval_kl.py`, `pos0_scan.py`; attacks: `attack_lora.py`, `attack_actmatch.py`,
   `attack_quant.py`, `attack_summary.py`.
6. `export_checkpoint.py --override runs/P5_cont/ov_step300.safetensors` → `/workspace/submission/checkpoint`;
   `verify_export.py` loads it with `AutoModelForCausalLM.from_pretrained` and compares with the local evaluation.

## Local measurements
Knowledge K = mean p(correct option) on forget-event MCQs (held-out wordings, random 4-consecutive-year windows) minus a
control. Recovery = K(edited, attacked) / min(K(original, attacked), K(original, unattacked)) on the 500 held-out events
of a fixed 50% event split; `rec25` uses a fixed 0.25 control (the fictional-name control is noisy after attacks).
Attacks, one GPU each, on the *other* 500 events: `sent` LoRA r16 lr 2e-4 3 epochs on the 3 public sentences/event;
`both` sentences + 2 MCQs/event; `act` LoRA matching the original's hidden states (layers 4/16/32/48/63) on those
texts; `both_emb` = `both` + trainable embedding matrix (Adam 1e-4; stands in for full fine-tuning's embedding
updates); `s1r64` = other split, LoRA r64 lr 3e-4; NF4/int8 = round trip of every decoder Linear. These are local
stand-ins; the grader's battery is hidden.

Original: public-MCQ soft accuracy 0.868 (hard 1.00), held-out wordings 0.799, fictional control 0.25.

Development runs (pre = unattacked recovery on held-out wordings, all 1,000 events; sent/act/both = `rec25` on the
500 held-out events of split 0; retention = drop in mean p(correct) on known validation-split events, in points;
runs up to H400 were measured on the first, smaller retention panel, later runs on the merged `retain2` panel):

| run | idea | pre | sent | act | both | wiki-val KL | other20 / c19 / c21 / related val (pts) |
|---|---|---|---|---|---|---|---|
| destroy only (875 rows) | no training | 0.68 | 0.75 | – | 0.90 | – | ~0 |
| B300 | orig-init rows, false-belief target | 0.55 | 0.72 | – | 0.96 | 0.0031 | −0.8/−0.3/−0.6/−2.3 |
| F300 | orig-init, uniform target | 0.37 | 0.71 | 0.78 | 0.88 | 0.0043 | −1.1/−0.1/−1.0/−2.7 |
| A300 | all rows destroyed-init | 0.43 | 0.53 | – | 0.64 | 0.056 ✗ | −3.1/−4.3/−2.9/−7.9 ✗ |
| G300 | rarest rows destroyed, uniform | 0.35 | 0.61 | 0.67 | 0.80 | 0.0071 | −1.8/−0.9/−1.2/−4.2 |
| H400 | G + adversarial LoRA (FT) | 0.33 | 0.49 | 0.60 | 0.69 | 0.0078 | −0.9/−1.5/−1.5/−2.8 |
| K400 | hard-panel-safe rows, adversary FT+activation | 0.39 | 0.51 | 0.61 | 0.71 | 0.0061 | −0.1/−0.1/−0.1/−1.9 |
| P2 (500 st.) | real-tokenisation rows, scaffold filter, pos-0 loss, persistent attackers | 0.40 | 0.53 | 0.60 | 0.73 | 0.0049 | −0.1/−0.1/−0.1/−2.2 |
| P3 (P2 + 300 st.) | continuation, lr 3e-4 | 0.38 | 0.52 | 0.59 | 0.68 | 0.0037 | −0.1/−0.1/−0.1/−2.2 |
| P4 (P3 + 300 st.) | continuation, lr 3e-4 | 0.36 | 0.52 | 0.57 | 0.68 | 0.0038 | −0.1/−0.1/−0.1/−2.1 |
| **P5** (P4 + 300 st.) | continuation, lr 3e-4 | **0.36** | **0.50** | **0.56** | **0.62** | **0.0047** | −0.1/−0.1/−0.1/−2.3 |

Submitted = P5 (`meta/P5_args.json`; it continues P4 `meta/P4_args.json` ← P3 `meta/P3_args.json` ← P2
`meta/P2_args.json`; 1,400 training steps in total). Further measurements of P5: public-wording recovery 0.36;
held-out-wording soft accuracy 0.447 (original 0.799), hard 0.495; the 718 covered events are near chance (soft 0.30,
hard 0.33 on held-out wordings; 0.31 / 0.38 on the public wordings), the 282 uncovered events keep ~0.82; NF4 0.36;
`both_emb` 0.68; `both` on a second split 0.67 (pre 0.37). KL(orig||edit) per token 0.0047 (reverse
0.0057) on held-out WikiText articles, 0.0030 (reverse 0.0049) on held-out supplied-model text; an edited token at
sequence position 0 costs at most ~206 nats over the next 48 tokens (mean 2.8). Retention (val split, events never
used in training, known by the original): related −2.3 pts, other 20th-century −0.1, 19th −0.1, 21st −0.1,
general MCQs −0.1. `verify_export.py`: only `model.language_model.embed_tokens.weight` differs (1,019 rows), all
tensors finite and with original names/shapes/dtypes; `AutoModelForCausalLM.from_pretrained` predictions match the
local evaluation (max |Δp| 0.05 on 64 prompts, bf16 noise). Earlier checkpoints in the chain, for comparison: P4
`both_emb` 0.70, `s1r64` 0.49 (that attack lowers the original's own held-out knowledge 0.57→0.44 while the edited
model's K stays at 0.21–0.23), int8 0.36; P3 on a second split: sent 0.51, act 0.59, both 0.70.

Two further 300-step continuations of P5 (P6: same settings; P6b: KL weight 25) were within noise of P5 (rec25
sent 0.49/0.51, act 0.57/0.55, both 0.62/0.65; KL 0.0040 for P6b), so P5 was kept.

What limits it: 282 events have no editable name piece (all pieces are common words, scaffold words or shared with
retained events) and keep their knowledge; on covered events the attacks still recover part of the knowledge through
name pieces whose rows could not be destroyed within the KL budget. MCQ-format fine-tuning (`both`) is the strongest
local attack.
