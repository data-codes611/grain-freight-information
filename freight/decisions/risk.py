import numpy as np
from scipy.optimize import brentq

from freight.inference.bootstrap import blocks, draws


def risk(x, a):
    if a == 0:
        return x.mean(axis=0)
    return np.log(np.exp(a * x).mean(axis=0)) / a


def cutoff(x):
    if x.mean() >= 0:
        return 0.0
    assert x.max() > 0 and risk(x, 1.0) > 0
    return brentq(lambda a: risk(x, a), 0.0, 1.0)


def ce_intervals(g, a, length):
    # Use the same resampled month starts for the two actions.
    if a == 0:
        return blocks(g, ["xbase", "xfull", "delta"], length)
    w = g[["period", "xbase", "xfull"]].copy()
    w[["xbase", "xfull"]] = np.exp(a * w[["xbase", "xfull"]])
    a0 = blocks(w, ["xbase", "xfull"], length)
    # Bootstrap the ratio of means, never the ratio of marginal quantiles.
    grouped = w.groupby("period")
    t = grouped[["xbase", "xfull"]].sum().to_numpy()
    n = len(t)
    idx = draws(n, length)
    v = t[idx].sum(1)
    diff = np.log(v[:, 1] / v[:, 0]) / a
    return {
        **{k: np.log(v) / a for k, v in a0.items()},
        **{
            f"delta_{length}_{bound}": val
            for bound, val in zip(["lo", "hi"], np.quantile(diff, [0.025, 0.975]))
        },
    }
