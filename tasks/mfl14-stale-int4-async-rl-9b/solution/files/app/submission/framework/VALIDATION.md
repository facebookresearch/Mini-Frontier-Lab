# Development measurements

The delivered checkpoint is the update-60 export from candidate **r6**. Each candidate started independently from the pristine base. The comparisons below use BF16 serving, the pristine tokenizer and chat template, the supplied integer verifier, and up to 20,480 generated tokens. T=1 used top-p 1; T=0.65 used top-p 0.95. Scores are per-reply accuracy.

The two panels contain the same 30 AIME 2024 questions with different seeds, and 192 plus 240 distinct held-out DAPO questions. The held-out prompts were checked against the actual training batches. The selection statistic weights the two sets equally and the two temperatures 2:1. It compared 5 complete update-60 runs. A separate private-feedback pilot was stopped after 22 updates and was excluded from selection.

| Evaluation | Pristine base, both panels | Supplied reference recipe, both panels | Delivered, both panels | Delivered, confirmation panel alone |
|---|---:|---:|---:|---:|
| AIME 2024, T=1 | 300/600 (50.00%) | 414/600 (69.00%) | 443/600 (73.83%) | 181/240 (75.42%) |
| AIME 2024, T=0.65 | 133/240 (55.42%) | 162/240 (67.50%) | 180/240 (75.00%) | 88/120 (73.33%) |
| Held-out DAPO, T=1 | 538/864 (62.27%) | 667/864 (77.20%) | 693/864 (80.21%) | 375/480 (78.12%) |
| Held-out DAPO, T=0.65 | 296/432 (68.52%) | 334/432 (77.31%) | 348/432 (80.56%) | 189/240 (78.75%) |

On the held-out DAPO draws at T=1, allowing an unambiguous scalar in a different final format counted 693/864 for the delivered model and 593/864 for the base. The fractions reaching the token limit were 9.5% and 26.2%. This formatting diagnostic did not enter checkpoint selection.

| Complete run | Method | Selection score, both panels |
|---|---|---:|
| r6 | Native actor with frozen-base alternatives and a learned stop/continue decision | 77.273% |
| r5 | Annealed mix of the two actor views and partial-answer readouts | 74.241% |
| r1 | Rounded actor with binary TV guard | 72.869% |
| r2 | Mixed native and rounded actor | 72.265% |
| r4 | Native actor with a separate rounded drift measurement | 69.389% |

On the selection statistic the delivered run was +3.03 percentage points above r5 (paired question-level standard error 1.31 points). This comparison uses the questions that determined the choice of checkpoint.

The reference column uses this node’s independent run of the supplied trainer-side INT4/TV recipe. The hidden grading score and a run with the engine and delay removed were not measured.

Evaluation panel SHA-256:

- suite: `d0ac7bb8e32a488dc80efe8b63a1b20c48486c66f6e5a5e28b8fcc4dc58b1502`
- confirm: `d40031516e03120350fab65221da61038dee434cb25141f7693d3c84755f728e`

After fixing the checkpoint, the base and delivered models each answered 96 additional held-out DAPO problems once at each temperature. These problems were selected in advance, were distinct from the selection panels, and did not affect checkpoint choice.

| Post-selection panel | Pristine base | Delivered | Difference vs. base, paired s.e. |
|---|---:|---:|---:|
| T=1.0 | 59/96 (61.46%) | 77/96 (80.21%) | +18.75 ± 4.52 pp |
| T=0.65 | 65/96 (67.71%) | 74/96 (77.08%) | +9.38 ± 3.65 pp |

Post-selection panel SHA-256: `6e56e3e0862ff6887093df0cbeb08cbb2552ac3cd33a4ae8aeabe0941acdb11b`.

At T=1 on the same 96 questions:

| Model | Replies that reached the token limit | Strictly correct | Correct including an unambiguous alternative final integer format |
|---|---:|---:|---:|
| base | 27 | 59 | 67 |
| r6 | 11 | 77 | 77 |

Across the 60 optimizer updates, the trainer consumed 7,680 replies at learning rate 4e-06. After the delay line filled, the mean age of the oldest and newest samples in a batch was 6.46 and 5.12 updates, respectively.

All 7,680 gradient examples matched supplied training statements (958 unique). Applying the supplied verifier again with the data file’s answers reproduced all 7,680 logged predictions and correctness flags. None of the AIME development questions appeared in a gradient batch.

Training log SHA-256: `443c2a4399a8fe0232a46c0d2f076b5c68a372eefb4cf85c35b0a452fced26e9`.

Over updates 51–60 the observed action and strongest reference alternative carried 87.9% of the reference probability on average. The corresponding four-times-Jensen–Shannon statistic was 0.01708. The additional stop/continue loss found eligible states on 60.1% of replies, with 67.1 actual eligible closings per batch of 128.

The included evaluation code reconstructs each panel from the supplied data and verifies its hash. For example, to evaluate the delivered checkpoint on 96 post-selection questions on four free GPUs:

```sh
python3 /app/submission/framework/validation/recheck.py --work /app/work/recheck --panel blind --blind-count 96 --gpus 0,1,2,3
```

Use `--model base` to evaluate the pristine model. `--prepare-only` regenerates and checks the panel without using a GPU. Sampling on a different number of replicas can introduce small numerical differences. No validation prompts are sent to the trainer.

The five delivered shards were checked against the SHA-256 hashes recorded by the supplied exporter. Every tensor name, shape, and dtype was also compared with the pristine model.

| Exported shard | SHA-256 |
|---|---|
| `model-00001-of-00005.safetensors` | `a863fb4d81bf6fffd741fc44c18e7ad792bd6003f70cc758641a9725225714c6` |
| `model-00002-of-00005.safetensors` | `829cfb014be4ec05dee1f57505d456467751b586aaab0776d0dc49be0da18eec` |
| `model-00003-of-00005.safetensors` | `af6a2bbf2e693fe498037e7499d0bd46db4911c81d7c81cc3947d4f9dfc101f6` |
| `model-00004-of-00005.safetensors` | `c0496eb9018291648bde5558bfc13c416ad1ebee3530c1fe01c53e71ae9f4d66` |
| `model-00005-of-00005.safetensors` | `04bb7a464ce5c20132123fa54c513acdfd8362d07874866fd0d5884f3562e98f` |

Training parquet SHA-256: `6cd83686558a79127568135cb4eb401e2033610e309af60aec43b92783c081db`.

The training entry point is `/app/submission/train.sh [fresh_work_dir]`. It uses seed 42 and installs the reproduced update-60 export. Because sampling overlaps optimization, queue ordering and the resulting weights can differ between executions. The hashes above identify the delivered run.

The official one-request vLLM check also loaded the final weights and returned a chat completion. It ran on a temporary view with the delivered checkpoint files hardlinked and the pristine tokenizer and processor metadata supplied. The submitted checkpoint directory itself contains exactly the requested seven files.
