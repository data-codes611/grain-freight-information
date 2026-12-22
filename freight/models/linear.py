import numpy as np
import pandas as pd


def linear_forecast(sub):
    forecasts = []
    names = [f"empty_{k}_up_empty_anomaly13" for k in ["ark", "miss", "ohio"]]
    ctl = pd.get_dummies(sub[["location", "month"]].astype(str), drop_first=True, dtype=float)
    X = pd.concat([sub[["constant", "forward", "s", "days_to_delivery"]], ctl, sub[names]], axis=1)
    assert not X.isna().any().any()
    test = sub[sub.split == "test"]
    for cut, te in test.groupby(test.decision_at.dt.to_period("Q").dt.start_time):
        tr = sub[sub.mature_at < cut]
        assert tr.mature_at.max() < cut <= te.decision_at.min()
        y = (tr.target - tr.forward).to_numpy()
        z = te[["row_id", "location", "period", "horizon", "target", "forward"]].copy()
        z["fit_cut"], z["last_label"] = cut, tr.mature_at.max()
        for label, xs in [("base", X.drop(columns=names)), ("full", X)]:
            b, _, rank, _ = np.linalg.lstsq(xs.loc[tr.index], y, rcond=None)
            assert rank == xs.shape[1]
            z[label] = te.forward + xs.loc[te.index] @ b
            z["q" + label] = (z[label] > z.forward).astype(int)
            z["c" + label] = np.where(z["q" + label], z.forward, z.target)
            z["mae" + label] = (z[label] - z.target).abs()
        forecasts.append(z)
    return forecasts
