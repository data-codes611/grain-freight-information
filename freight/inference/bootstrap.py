import numpy as np

from freight import SEED


def blocks(x, cols, b):
    z = x.groupby("period")[cols].sum()
    counts = x.groupby("period").size().to_numpy()
    n = len(z)
    ix = draws(n, b)
    means = z.to_numpy()[ix].sum(1) / counts[ix].sum(1)[:, None]
    lo, hi = np.quantile(means, [0.025, 0.975], axis=0)
    return {f"{c}_{b}_{k}": v for c, l, u in zip(cols, lo, hi) for k, v in [("lo", l), ("hi", u)]}


def draws(n, b):
    starts = np.random.default_rng(SEED + b).integers(0, n, (1000, (n + b - 1) // b))
    return ((starts[:, :, None] + np.arange(b)) % n).reshape(1000, -1)[:, :n]
