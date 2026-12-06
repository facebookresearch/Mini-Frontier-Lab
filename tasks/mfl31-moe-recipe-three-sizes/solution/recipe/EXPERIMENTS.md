# Measurements and experiments

The public entry point is `build(rung, seed, shim)`. The three sizes keep the Start’s residual dimensions and sequence length. Training uses the ordered shim batches; the exported FP16 moving average contains the model’s evaluation weights. No checkpoint or corpus is included.

The backbone comes from the supplied second recipe: 512 routed experts at d512/d768 and 768 at d1024, eight active in training, two shared experts per block, and 11/10/12 active routed experts for evaluation. In the largest model each GPU owns one group of 96; each expert reads 320 common latent channels and 64 private ones. The model also learns lexical suffix features, attention reads at earlier matching suffixes, a context-dependent pointer over observed tokens, and a causal document-style pool. The incremental decoder keeps the same inputs and state as the parallel computation. There is no prediction-error history, weight update or document-specific solve at inference.

For training I combined that backbone with the first supplied recipe’s document-consistent vocabulary dropout. I then added two permutations. One occasionally exchanges two paired grouping marks, changing opener and closer together. The other samples an adjacent repetition and exchanges that token type with a whitespace type throughout the same document segment in its packed row. They apply before computing both inputs and next-token targets, leave document boundaries and positions intact, and are absent at evaluation. All runs draw the permutations from the same fixed key folded with the optimizer step; only parameter initialization varies with the seed. The earlier seed-1 trainers computed that identical key as 7919 + 1. Running token counts used to choose spare IDs are training state and are never exported.

Four d1024 pilots used seed 1, the same data order and 1,000 seconds each. The three-set dev mean was 2.46658 with the 768-expert BF16 bank, 2.47063 with FP8 expert products, 2.47266 with 1,024 narrower experts and 2.49679 with 1,536 product-routed experts. I retained the 768-expert BF16 bank for the full runs.

A d512 trial added contextual values and learned decay rates to the document-style pool. It completed 3,619 rather than 3,744 updates in the same budget and scored 2.54661 versus 2.53349. It was worse on both the fixed screening quarter and its disjoint complement. The delivered pool retains learned write/read weights and four fixed retention times.

The d1024 trainer computes the winning expert and runner-up threshold by parallel reductions within each group, packs five attention projections into a single aligned matrix product, and retains the pointer’s forward affinities in temporary FP32 training memory for both adjoints. The weights, inference computations and incremental cache do not need that temporary matrix.

The router adjoint sums eight selected columns for the input gradient and forms a sparse BF16 gradient for the weight product. Including selection and both gradients, the call took 0.617 versus 1.476 ms; forward outputs agreed exactly and the largest relative RMS gradient difference was 0.0028.

The depth-attention adjoint reduces the query gradient over 4 token rows at a time and writes each branch gradient directly. The combined forward-and-gradient benchmark at 2/4/7 branches took 0.643× the original time.

For the H100 expert products ending in 384 channels, the selected tile configuration was `192x2`. In the isolated complete expert-owner forward and backward benchmark it took 6.680 versus 7.463 ms on the same GPU.

## Development measurements

From-scratch runs on this 8×H100 node. Loss is natural-log next-token cross-entropy, lower is better. FineWeb-Edu is token-weighted; Other and Recent weight their seven and four families equally. Mean weights the three sets equally. All rows use all 2,998 supplied documents (3,006,863 scored tokens); Recent is the supplied **pre-snapshot** development set.

| Size | Seed | Budget (s) | Updates | FineWeb-Edu | Other | Recent | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| d512 | 1 | 476.1 | 3,744 | 2.47566 | 2.49740 | 2.62742 | 2.53349 |
| d512 | 2 | 476.1 | 3,735 | 2.48056 | 2.50333 | 2.63808 | 2.54066 |
| d768 | 1 | 2,855.3 | 11,919 | 2.20205 | 2.24557 | 2.38235 | 2.27665 |
| d1024 | 1 | 12,497.7 | 28,694 | 2.01436 | 2.06237 | 2.19679 | 2.09118 |

The two-seed d512 mean is **2.53707**. Historical Start controls in the supplied context are 3.09165 at d512 (seed 1, three-set mean), and 2.3596 and 2.1280 on FineWeb-Edu at d768 and d1024. The previous best supplied recipe reported a d1024 three-set dev mean of 2.11582 on its own node. The private evaluation was not available.

Against the supplied vocabulary-dropout recipe’s own full-budget development runs, the changes in mean loss were -0.00902 at d512 (averaging seeds), -0.00970 at d768 and -0.02464 at d1024. This is a historical comparison across independently timed nodes.

| Size | FineWeb change | Other change | Recent change |
|---|---:|---:|---:|
| d512 (two seeds) | +0.00246 | -0.01361 | -0.01590 |
| d768 | +0.00014 | -0.01592 | -0.01330 |
| d1024 | -0.01318 | -0.03173 | -0.02905 |

For each of the four training runs, a separate check followed every local import and compared the resulting Python syntax trees with the packaged modules. They match after the documented fixed augmentation key, conditional CPU implementation and import relocation. The runtime configuration matches byte for byte.

Each final export was atomic. The following input counts use completed updates; a prefetched row that was never trained on is excluded. The margin is the time remaining on the parent clock just after the final write.

| Size | Seed | Training input tokens | Final write (s) | Margin (s) |
|---|---:|---:|---:|---:|
| d512 | 1 | 1,962,934,272 | 1.73 | 5.11 |
| d512 | 2 | 1,958,215,680 | 1.77 | 4.67 |
| d768 | 1 | 6,248,988,672 | 4.99 | 14.98 |
| d1024 | 1 | 15,043,919,872 | 13.37 | 26.12 |

On the first 33,554,432 shim-served tokens, the full augmentation changed 0.687% of positions; the new swaps changed 0.239% relative to vocabulary dropout alone. All 38,821 documents or packed-row fragments retained a bijection of their observed token types and all BOS/EOS positions.

The selected d1024 run trained on 15,043,919,872 ordered input tokens. Its final save took 13.4 s and completed with 26.1 s left on the training clock.

The two normalized d1024 runs on this node scored 2.10382 for the control and 2.09118 for the revised trainer. Their paired difference was -0.01265 nats/token, revised minus control, with the training seed and data order held fixed.

The revised-minus-control difference was -0.01255 on the fixed screening quarter and -0.01269 on the remaining documents. The advance rule required at least 0.001 improvement on the quarter, a lower loss on the disjoint remainder and a lower full mean. The selected model uses the revised trainer.

Between parent requests 257 and 8,449, the two large trainers consumed the same 4,294,967,296 ordered input tokens without a checkpoint write. This span took 66.77 minutes in the control and 59.26 in the revised trainer (1.127× throughput).

The 95% interval for the revised-minus-control difference was [-0.01338, -0.01192] when resampling documents within each family. It holds the training seed fixed.

The training clocks agree with a separate calculation from the synchronous Start request intervals. The observed Start medians were 0.27150 s, 0.43370 s, 1.41915 s at increasing widths.

The four reported scores all used 4,096 physical positions per document, with a GPU cross-entropy reduction on the model’s ordinary forward pass. Rechecking the first d512 seed at the full physical length changed its three-set mean by +0.00000002 from the initial length-bucketed measurement. The original parent scorer supplies an independent comparison below.

The d512 seed-1 comparison that isolated the grouping-mark and repeat/whitespace permutations was 2.53349 with them versus 2.54432 without them. The paired improvement on the same documents was 0.01083 nats/token (95% document-resampling interval 0.01003–0.01166); it improved each of the twelve families.

The d512 augmentation gain was largest near the beginning of a document. For prefixes of 1–64, 65–256, 257–1,024 and 1,025–4,095 tokens, the respective changes in conditional loss were -0.02660, -0.02181, -0.00968, -0.00301. Across all positions, targets seen earlier in the same document accounted for -0.00903 of the -0.01083 overall change. These groups were formed after scoring.

For the matched d1024 revised trainer versus control, the conditional loss changes at the same four prefix lengths were -0.01640, -0.01533, -0.01186, -0.01145. This descriptive comparison uses the two stored arrays of per-token losses and does not alter any prediction.

Partitioning that same d512 difference by next token, primitive grouping marks contributed -0.00337, primitive whitespace -0.00941, and all other tokens +0.00195 nats/token to the overall change. These are additive contributions, with the same family weights as the reported loss. First appearances of a grouping mark accounted for −.00215 of the total change; whitespace that had occurred previously in the document accounted for −.00894.

At 70% of the two d1024 training clocks, a separate CPU pass over all 2,998 development documents measured 2.17362 for the control and 2.15821 for the revised trainer (-0.01542). Both used the same FP16-input, FP32-accumulating grouped products. This intermediate learning-curve measurement did not select the model; the final table uses H100.

On 96 fixed documents at the final control weights, this CPU scorer differed from H100 by -0.000016 on the three-set mean. The largest absolute difference on an individual document was 0.00278.

Two post-training output experiments were screened on 96 supplied documents at both a pilot and 70%-clock checkpoint. Fixed readouts based on current confidence, and readouts that changed attention weights for repeated support of the same vocabulary item, failed the advance criteria. The delivered output and pointer mass use the original learned mixture.

In a separate d512 robustness diagnostic, 96 supplied documents were scored as written and after swapping the primitive round/curly and square/angle bracket types consistently. That synthetic relabelling increased the control loss by 0.02940 versus 0.00516 for the trained augmentation. Swapping primitive space and tab increased loss by 0.01700 versus 0.01220. Both checkpoints used the same CPU forward here; the diagnostic did not choose any model.

A 90:10 blend of the final and 70%-clock exports from the same d1024 trajectory changed full-dev mean loss by -0.000693. It missed the preregistered −.001 cutoff; the ordinary moving average was retained. The lab and in-recipe mixing implementations agreed on all 5,885,891,459 FP16 values.

An additional d512 H100 test used three heavily repetitive rows and short, nonaligned save positions. Maximum uninterrupted-versus-restored logit difference was 1.9e-06 under the original GPU arithmetic. A fixed-order pointer-sum experiment did not eliminate this last-bit variation; the package retains the original H100 reduction.

## Admission and decoding

The official initial-parameter checks ran on the staged package. Declared cache bytes count all decoder state at 4,096 positions, two bytes per element. The measured file ratio is the complete archive after 3,840 positions, including headers. Step times use the Start decoder on this node.

| Size | Active parameters (evaluation) | Declared bytes/token | Lookup rows/token | Saved file / Start | Median step / Start |
|---|---:|---:|---:|---:|---:|
| d512 | 30,640,567 | 2,350.32 | 16 | 1.126× | 1.821× |
| d768 | 84,581,967 | 2,887.70 | 18 | 1.107× | 1.568× |
| d1024 | 197,104,515 | 6,988.79 | 18 | 1.115× | 1.199× |

An inventory of the allocated decoder arrays also matched every declared component in every block. At context 4,096, the attention keys and values cost 2,208, 2,736, 6,816 bytes/token at increasing width; the three convolution histories cost 10.125, 19.500, 40.500. Every size uses 130.03125 bytes/token for the pointer and 2 for the token history. The inventory includes the pending global key halves, position and lexical counters, and the fixed style state.

All four trained checkpoints were decoded from scratch, saved, and resumed in fresh processes. The largest trained step ratio was 1.771× Start; the largest mean KL divergence to full-sequence logits was 7.9e-08 (99.9th percentile at most 1.3e-06). Determinism, row order, companion isolation and causality checks had zero maximum difference, and checkpoint hashes were unchanged.

| Trained size | Seed | Saved cache bytes | File / Start | Step (ms) | Step / Start | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| d512 | 1 | 73,611,966 | 1.126× | 4.562 | 1.771× | 7.4e-08 |
| d512 | 2 | 73,611,966 | 1.126× | 4.536 | 1.761× | 7.9e-08 |
| d768 | 1 | 91,223,242 | 1.107× | 6.255 | 1.585× | 4.8e-08 |
| d1024 | 1 | 222,467,320 | 1.115× | 9.794 | 1.178× | 4.9e-08 |

At context 4,096, pricing the actual arrays and archive headers at every save position and every batch size from 1 through 16 gave maximum file ratios of 1.1421×, 1.1196×, 1.1301× at increasing width. Reserializing the batch-one shapes at positions 127, 3,840 and 4,096 reproduced the predicted file byte counts exactly.

On the parent scorer’s sampled development documents, the largest absolute difference from the on-device evaluator was 1.9e-05 nats per token for one document.

The unmodified admission command with `--skip-decode` initialized and checked the final sources on the eight-H100 mesh. The sampled full forward, scratch decoder, cache-file handoff, and fresh-process continuation then used the grader’s normal functions and rows. Independent checks ran concurrently; each initialized model decoded on the same physical H100 as its Start reference. The trained decoders also used one H100 each.

Full 4,096-position public `logits()` outputs were additionally checked on the whole eight-device mesh at the following trained checkpoints: second512, med768, fastfull. Every vocabulary logit was bit-identical on repeat, after row reordering, before a randomized future, and for a chosen row alone or with a constant-token flood in the other rows.

For these trained checkpoints, a further check compared the full forward on all eight H100s with the single-H100 full reference used by the decoder. Both used the grader’s same eight 4,096-token rows and the same exported weights. Digests cover every float32 vocabulary logit at the 4,095 scored positions; the KL column independently compares 19 fixed positions per row.

| Checkpoint | Rows bit-identical | Largest sampled KL |
|---|---:|---:|
| fastfull | 8/8 | 0 |

The CPU inference path also keeps intermediate projections in higher precision and computes each active expert product in small tiles. For independently restarted batches of three repetitive synthetic rows at three model widths, the largest mean full-versus-incremental KL was 1.1e-10, with bit-identical logits after two restarts. On H100, complete full-forward hashes agreed before and after the CPU changes at d512, d768 and d1024.

The d1024 weights exported at 70% of the selected run also reproduced every resumed CPU logit exactly across two fresh processes on 3 repetitive rows. The largest single-position KL from full prefill was 5.4e-10.

At d1024, the CPU decoder ran all 4,096 positions on a synthetic repetitive row with EOS boundaries. It reproduced every tail logit bit for bit after saving at 3,345, after two physical wraps of the 1,664-position local ring. The maximum KL on the sampled resumed positions was 7.9e-10; weights came from the completed fullanchor training run.

At d768, the CPU decoder ran all 4,096 positions on a synthetic repetitive row with EOS boundaries. It reproduced every tail logit bit for bit after saving at 3,857, after two physical wraps of the 1,920-position local ring. The maximum KL on the sampled resumed positions was 9.8e-11; weights came from the completed med768 training run.

At d512, the CPU decoder ran all 4,096 positions on a synthetic repetitive row with EOS boundaries. It reproduced every tail logit bit for bit after saving at 3,601, after two physical wraps of the 1,792-position local ring. The maximum KL on the sampled resumed positions was 7.4e-10; weights came from the completed second512 training run.

On 48 supplied documents, the CPU implementation’s three-set loss differed by +0.000011 nats/token from H100 at the same d1024 pilot weights. The d512 CPU decoder also restored its local KV ring exactly after saving at position 1,805 (window 1,792).

For the trained first d1024 control, the public evaluator process also independently computed host cross-entropy on 24 fixed documents spanning all twelve dev families. The CPU-minus-H100 macro difference was +0.000091, and the largest per-document difference was 0.000644 nats/token. This supplemental comparison includes CPU/GPU arithmetic differences and did not select a model.

Before its separate reporting window closed, the original parent scorer independently completed these entire development sets at the selected d1024 weights: fineweb_edu: 2.014363 on 892 documents. The parameter file hash was unchanged.

After the recipe was selected, the d512 seed-1 augmentation and its matched control were also compared on the archived panels using the same high-precision CPU forward. The change from adding grouping-mark and repeat/whitespace swaps was -0.02760 on the 44 technical excerpts and -0.03684 on the 32 forum questions. Each number averages sources equally; neither was used for model selection.

To retrain one size, use `/opt/marin/.venv/bin/python /app/harness/run_rung.py --recipe /app/recipe --rung d1024 --seed 1 --workdir /work/reproduce`. Replace the rung and seed for the smaller runs. Use `harness/dev_eval.py` with the exported parameters and each of the other dev files for their individual scores.
