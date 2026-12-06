"""Scores, intervals and paired comparisons exactly as the independent AIME grading agent computes them.

Inputs are per-reply verdict rows {item_id, draw_index, correct(bool), finish_reason} for one condition, or two
conditions graded in ONE job on the same items and seeds. No panel contents. Pure Python, no dependencies.

Definitions (frozen; these reproduce every recorded grade):
  pass@1                mean correctness over all graded replies (= mean over items of per-item pass rates when every
                        item has the same number of draws)
  per-item rate         correct draws of the item / draws per item
  CI                    problem-cluster percentile bootstrap: 10,000 resamples of the item list with replacement
                        (Python random.Random(seed).randrange), statistic = mean of resampled per-item values,
                        quantiles 2.5% and 97.5% with linear interpolation between order statistics
  paired difference     A minus B = mean over items of (rate_A - rate_B); CI as above on the per-item differences
                        (both conditions resampled with the same items)
Bootstrap seeds (recorded with every grade; use these to reproduce intervals bit for bit):
  AIME, one year        20261022 + year                       (e.g. 2025 -> 20263047)
  AIME, years pooled    20261022                              (e.g. AIME25+26 pooled over 60 items)
  HMMT, single          int.from_bytes(sha256(b"hmmt-feb-bootstrap|<scope>")[:4], "big")
  HMMT, paired          int.from_bytes(sha256(b"hmmt-feb-paired-bootstrap|<scope>")[:4], "big")
                        scope is "2025", "2026" or "all"
"""
import hashlib
import random

REPS = 10000
AIME_SEED_BASE = 20261022


def aime_seed(years):
    years = sorted(set(years))
    return AIME_SEED_BASE + years[0] if len(years) == 1 else AIME_SEED_BASE


def hmmt_seed(scope, paired=False):
    kind = 'hmmt-feb-paired-bootstrap' if paired else 'hmmt-feb-bootstrap'
    return int.from_bytes(hashlib.sha256(f'{kind}|{scope}'.encode()).digest()[:4], 'big')


def percentile_ci(values, seed, reps=REPS):
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))

    def q(p):
        loc = p * (len(samples) - 1)
        lo = int(loc)
        hi = min(lo + 1, len(samples) - 1)
        return samples[lo] + (loc - lo) * (samples[hi] - samples[lo])
    return [q(0.025), q(0.975)]


def per_item_rates(rows, item_ids, draws):
    """rows: {(item_id, draw_index): bool or row with 'correct'} -> list of per-item pass rates in item_ids order."""
    def ok(v):
        return bool(v['correct'] if isinstance(v, dict) else v)
    missing = [(i, d) for i in item_ids for d in range(draws) if (i, d) not in rows]
    if missing:
        raise ValueError(f'{len(missing)} replies missing, e.g. {missing[:3]}: an incomplete run is an error, never a score')
    return [sum(ok(rows[(i, d)]) for d in range(draws)) / draws for i in item_ids]


def single(rows, item_ids, draws, seed):
    rates = per_item_rates(rows, item_ids, draws)
    correct = sum(round(r * draws) for r in rates)
    return {'correct': correct, 'graded': len(item_ids) * draws, 'pass_at_1': correct / (len(item_ids) * draws),
            'ci95': percentile_ci(rates, seed), 'bootstrap_seed': seed, 'items': len(item_ids), 'draws_per_item': draws}


def paired(rows_a, rows_b, item_ids, draws, seed):
    """A minus B for two conditions graded in one job on the same items and seeds."""
    ra, rb = per_item_rates(rows_a, item_ids, draws), per_item_rates(rows_b, item_ids, draws)
    diffs = [a - b for a, b in zip(ra, rb)]
    return {'difference': sum(diffs) / len(diffs), 'ci95': percentile_ci(diffs, seed), 'bootstrap_seed': seed,
            'pass_at_1_A': sum(ra) / len(ra), 'pass_at_1_B': sum(rb) / len(rb),
            'items_A_better': sum(d > 0 for d in diffs), 'items_B_better': sum(d < 0 for d in diffs), 'items_tied': sum(d == 0 for d in diffs)}


# Verdict helpers for the three AIME-graded tasks (thresholds come from the challenge specs; see the kit README).
def clears_pass_paired_gain(paired_result):
    """Distillation Pass: same-job paired gain over the matched start with a lower 95% bound above 0."""
    return paired_result['ci95'][0] > 0


def clears_quality_gate(paired_result, margin=-0.05):
    """Speculative quality gate: paired HMMT difference (candidate minus control, symbolic score) above the margin.
    The challenge spec states the margin on the difference; the kit reports both the point estimate and the lower
    95% bound against it, and the task's own rule decides which one gates (see README: 'Reading the -0.05 gate')."""
    return {'point_estimate_above_margin': paired_result['difference'] > margin,
            'lower_bound_above_margin': paired_result['ci95'][0] > margin}
