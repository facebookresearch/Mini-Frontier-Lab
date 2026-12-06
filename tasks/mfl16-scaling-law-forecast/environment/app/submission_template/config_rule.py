"""config(N, D) -> base_train.py arguments for a model of about N parameters trained on D tokens.

This is the starter's rule: nanochat 92d63d4's depth family (model_dim = 64 x depth rounded up to 128,
head_dim 128, value embeddings, SSSL windows), the depth whose N is nearest to N in log space, and --target-tokens D.
Everything else (batch size, learning rates, weight decay) follows nanochat's built-in rule in base_train.py.

N is the launcher's convention: transformer matrices + lm_head (no input or value embeddings), as the launcher's FLOP
probe reports it. --data-dir, --dev-stream, --out-dir, --seed and --skip-shards are added at launch; config() must not
set them (or --flop-probe or --resume-from-step).
"""
import math

V, SEQ = 32768, 2048
DEPTHS = range(4, 33)


def family_n(depth):
    d = ((64 * depth + 127) // 128) * 128
    h = d // 128
    ve = sum(1 for i in range(depth) if i % 2 == (depth - 1) % 2)
    return depth * 12 * d * d + ve * 12 * h + V * d


def config(N, D):
    depth = min(DEPTHS, key=lambda k: abs(math.log(family_n(k) / N)))
    return [f"--depth={depth}", f"--target-tokens={int(D)}", f"--device-batch-size={16 if depth >= 20 else 32}"]
