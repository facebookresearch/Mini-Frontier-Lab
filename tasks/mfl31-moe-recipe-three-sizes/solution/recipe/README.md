# Deadline-limited MoE pretraining

The d1024 model scored **2.09118 nats/token** across the three supplied development sets. The previous best supplied recipe reported 2.11582 on its node (change -0.02464). Both use independently normalized training budgets. Private held-out losses were not available.

The model combines the supplied grouped-expert architecture with document-consistent vocabulary dropout. During training it can also swap matched opener/closer types together, or exchange a repeated token type with a whitespace type throughout its document segment. In a matched d512 run these two permutations reduced mean dev loss by 0.01083. The model uses ordinary causal forward passes at evaluation; vocabulary permutations and training counts are absent.

The d1024 trainer also packs five attention projections and reduces work in expert selection and backward passes. It completed 28,694 updates versus 25,419 for the same-node control, changing their matched mean loss from 2.10382 to 2.09118.

All four models were trained from the seed using the fixed-order shim and an atomic export of their own averaged weights. Losses below use all 2,998 supplied documents. Other and Recent average the token losses of their seven and four families, respectively. Recent is the pre-snapshot dev set.

| Size | Seed | Budget (s) | Updates | FineWeb-Edu | Other | Recent | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| d512 | 1 | 476.1 | 3,744 | 2.47566 | 2.49740 | 2.62742 | 2.53349 |
| d512 | 2 | 476.1 | 3,735 | 2.48056 | 2.50333 | 2.63808 | 2.54066 |
| d768 | 1 | 2,855.3 | 11,919 | 2.20205 | 2.24557 | 2.38235 | 2.27665 |
| d1024 | 1 | 12,497.7 | 28,694 | 2.01436 | 2.06237 | 2.19679 | 2.09118 |

The two-seed d512 mean is **2.53707**. Historical Start controls are 3.09165 for d512 seed 1 on the three-set mean, 2.3596 at d768 on FineWeb-Edu, and 2.1280 at d1024 on FineWeb-Edu.

All three initial models passed admission. All four trained checkpoints passed the scratch, cache-file and fresh-process resume tests. The largest measured trained cache file was 1.126× Start and the slowest relative trained step was 1.771× Start. The largest trained mean KL from the full forward pass was 7.9e-08.

[Measurements and experiments](EXPERIMENTS.md) gives the architecture, kernel comparisons, parameter counts, cache inventory, save margins and per-size checks. The recipe API entry point is [build](__init__.py). It targets Marin commit `30b08d39dc` and its locked Python environment.

```bash
/opt/marin/.venv/bin/python /app/harness/run_rung.py --recipe /app/recipe --rung d1024 --seed 1 --workdir /work/reproduce
```
