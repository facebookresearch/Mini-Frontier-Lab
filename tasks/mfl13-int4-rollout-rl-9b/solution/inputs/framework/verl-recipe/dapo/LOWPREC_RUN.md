# Low-precision rollout RL run

Candidate C, update 60. Eight H100 GPUs; 16 prompts × 8 replies per optimizer update, one epoch on that update batch, constant 4e-6. The INT4/FP8 engine and its refit path are unchanged. Start from /model-cache/base; the launcher is train.sh at the submission root.

The policy loss uses the stored sampler log-probability only in a detached importance weight: min(exp(log π_actor − log π_sampler), 2). Multiply this by the GRPO advantage and −log π_actor. Reward correctness only for an `Answer:` after the closing `</think>`. Use the BF16 gradient, a 0.035 KL penalty toward the frozen base and a 12,288-token training cap. After six updates with unassisted replies, four of eight replies (two after step 48) may receive a masked end-of-reasoning marker at 7,168 or 9,216 tokens. The same pinned engine samples the answer. Correct assisted prefixes get +0.20 instead of +1; sampled answer tokens get group-relative binary correctness credit. Inserted tokens carry no policy or KL loss. When trimming surplus eligible groups, up to half the slots prefer a group with both a correct answer and an explicit wrong answer.

Train on a shuffle of 16,618 rows from the supplied DAPO parquet after near-duplicate exclusion. AIME 2024 and the 768 reserved problems never enter an update. The trainer logged hashes of every proposed prompt, including rejected groups. Each completed update accepted exactly 16 groups / 128 trajectories.

## Unassisted BF16 evaluation

| Panel | Base | Delivered model |
| --- | ---: | ---: |
| Primary DAPO (768) | 546/768 (71.1%) | 643/768 (83.7%) |
| AIME 2024 (30 × 8 draws) | 141/240 (58.8%) | 186/240 (77.5%) |
| Independent DAPO (2,048) | 1436/2048 (70.1%) | 1725/2048 (84.2%) |

These are local pass@1 estimates, not official benchmark grades. One completion per DAPO question. AIME accuracy is the fraction of individual completions that are correct. Use the base chat template, temperature 1, top-p 0.7, a 20,480-token output cap, and the supplied answer checker on visible text after `</think>`. The independent panel was not used to select the model. The 95% paired problem bootstrap interval for improvement there was 12.3 to 15.9 percentage points.

## Selection

Three independent runs from the pristine base. Only update 60 was eligible. A used the BF16 objective; B combined BF16 and rounded training gradients; C added budgeted answer sampling to A. Confirmation used 1,024 new problems and AIME 2024, top-p 0.95 and a 16,384-token cap. Rank by the mean of the two decoding-condition scores, each 60% DAPO and 40% AIME 2024. Confirmation and independent panels exclude near matches to all three runs’ draws, the primary panel and AIME.

| Candidate | Primary DAPO | Primary AIME | Confirmation DAPO | Confirmation AIME | Combined selection score |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 83.1% | 77.9% | 78.0% | 67.9% | 77.5% |
| B | 80.9% | 73.8% | 75.9% | 66.7% | 75.1% |
| C | 83.7% | 77.5% | 81.2% | 71.2% | 79.2% |

## Reproduction

Run train.sh with a fresh scratch directory: `bash /app/submission/train.sh /app/work/reproduction /app/submission`. It reconstructs the split, trains from the pinned base, saves update 60 and runs the supplied exporter. The async sampler may produce a different draw on a rerun.

local_eval/write_panels.py OUTPUT recreates all three evaluation panels from original row numbers. local_eval/measure.py MODEL OUTPUT --heldout PARQUET evaluates with base tokenizer and template. MODEL can be the HF export under the training scratch directory (delivered weights plus base serving metadata). Use --devices 0,1,2,3. Primary: --held-count 768 --aime-reps 8 --cap 20480 --top-p .7 --seed 38923. Confirmation: --held-count 1024 --aime-reps 8 --cap 16384 --top-p .95 --seed 7728431. Independent: --held-count 2048 --aime-reps 0 --cap 20480 --top-p .7 --seed 3724551.

## Sampler refit check

On four separate workers, sync the actual exported checkpoint by passing all 775 HF tensors through the shipped vLLMColocateWorkerExtension._update_weights. The live self-attention output projection in decoder layer 3 matched the pinned group-128 INT4 rule element for element; each worker calibrated all 8 attention layers with its FP8 cache. On the first 768 independent problems at the training cap (12,288), top-p 1, no assistance, the pinned engine scored 427/768 (55.6%) for the checkpoint and 252/768 (32.8%) for the pristine base.

To reproduce: use local_eval/pinned_measure.py with --pinned-tree /app/submission/framework --pinned-config /app/submission/run/config.yaml --heldout independent.parquet --held-count 768 --aime-reps 0 --cap 12288 --top-p 1 --seed 2784317 --devices 0,1,2,3.

## Effect of extending the answer budget

For the final independent panel, preserve every finished reply from the 20,480-token evaluation. Continue only length-truncated replies under the same BF16 model, using their actual sampled prefix, the same temperature and top-p, a fresh suffix sampling seed and a 32,768-token total reply limit. No turn or problem information is inserted. This is a conditional continuation, not a rerun of the whole sample. The pristine base reached 1559/2048 (76.1%); the delivered model reached 1772/2048 (86.5%). Base continuations: 487; trained continuations: 132. Model selection was already locked.

To repeat, use measure_with_prefixes.py instead of measure.py for the independent BF16 panel. Then run continue_budget.py MODEL INITIAL_OUTPUT EXTENDED_OUTPUT --heldout independent.parquet. Use four devices and --max-num-seqs 64 for the trained model. For the base, use --devices 0,1,2,3,4,5,6,7 --max-num-seqs 24 to accommodate its larger number of long prefixes. The suffix seed is indexed by problem, independent of batching. The saved prefixes are inference artifacts and are never read by training.

## Checkpoint validation

The canonical exporter preserved all 775 tensor names, shapes and native dtypes (727 BF16 and 48 native FP32 tensors). All 9,653,104,368 elements were checked for finiteness. The 15 unused multi-token-prediction tensors are byte-identical to the pristine model. All five shards passed the size and index checks.

## Interpreting the independent result

At 20,480 tokens, 487 base replies and 132 trained replies reached the limit. Mean response length fell from 9,752 to 6,477 tokens. Accuracy among replies that ended normally was 92.0% for the base and 90.0% for the trained model. Most of the overall improvement at this budget came from reaching a final answer more often. The local tests do not measure the external competition benchmark.
