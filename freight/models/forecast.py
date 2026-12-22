import numpy as np
import pandas as pd

from .estimators import estimator
from .sample import sample
from .validation import select


def forecast(job):
    mode, horizon, family, param = job
    data, test, features = sample(mode, horizon)
    scores = {}
    if param is None:
        param, scores = select(data, features, family, mode)
    tuning = [(mode, horizon, family, p, score, p == param) for p, score in scores.items()]
    parts = []
    for cut, te in test.groupby(test.decision_at.dt.to_period("Q").dt.start_time):
        train = data[data.mature_at < cut]
        if mode == "rolling":
            train = train[train.date >= cut - pd.Timedelta(weeks=520)]
        assert train.mature_at.max() < cut <= te.decision_at.min()
        assert set(train.row_id).isdisjoint(te.row_id)
        sub = te[["row_id", "horizon", "location", "period", "forward", "target", "date"]].copy()
        sub["family"], sub["mode"], sub["param"] = family, mode, param
        sub["fit_cut"], sub["last_label"], sub["n_train"] = cut, train.mature_at.max(), len(train)
        for v, cols in features.items():
            model = estimator(family, param).fit(train[cols], train.basis)
            pred = model.predict(te[cols])
            sub[v] = (
                te.forward + pred
                if mode in ("spread", "fixed_spread")
                else te.forward * (1 + np.maximum(pred, -0.99))
            )
        parts.append(sub)
    result = pd.concat(parts, ignore_index=True)
    assert len(result) == len(test) and result.row_id.is_unique
    print(mode, horizon, family, param, len(result), flush=True)
    return result, tuning
