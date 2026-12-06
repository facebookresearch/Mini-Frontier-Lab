"""predict(N, D) -> (median, p10, p90): your forecast of the held-out bits per byte of a model trained with your
training code and your config_rule.config(N, D), at the realized N (launcher convention) and tokens D.

The starter ships no fitter and no forecast: write your own. predict() is called in an isolated Python process
(python -I -B, no network, an empty working directory, numpy and scipy available) for the 12 grid points and your
big run, before anything is trained. Return three finite numbers with p10 <= median <= p90.
"""


def predict(N, D):
    raise NotImplementedError("write your forecast")
