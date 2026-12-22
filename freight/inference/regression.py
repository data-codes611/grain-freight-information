import numpy as np
import pandas as pd
from scipy.stats import chi2


def fit(x, y, periods, lag):
    names = list(x)
    a = x.to_numpy(float)
    coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    assert rank == a.shape[1]
    err = y - a @ coef
    months = pd.PeriodIndex(periods, freq="M")
    score = (
        pd.DataFrame(a * err[:, None])
        .groupby(months)
        .sum()
        .reindex(pd.period_range(months.min(), months.max(), freq="M"), fill_value=0)
        .to_numpy()
    )
    # Bartlett window on the full calendar, including zero scores at missing dates.
    meat = score.T @ score
    for k in range(1, lag + 1):
        cross = score[k:].T @ score[:-k]
        meat += (1 - k / (lag + 1)) * (cross + cross.T)
    bread = np.linalg.inv(a.T @ a)
    cov = bread @ meat @ bread
    assert np.min(np.linalg.eigvalsh(cov)) > -1e-8
    np.testing.assert_allclose(a.T @ err, 0, atol=1e-5)
    return (
        pd.Series(coef, index=names),
        pd.DataFrame(cov, index=names, columns=names),
        1 - err.var() / y.var(),
    )


def wald(b, v, keys, target):
    diff = b[keys].to_numpy() - target
    stat = diff @ np.linalg.solve(v.loc[keys, keys].to_numpy(), diff)
    return stat, chi2.sf(stat, len(keys))
