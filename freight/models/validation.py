import numpy as np
import pandas as pd

from .estimators import estimator


def select(data, features, family, mode):
    grid = [0.1, 10, 1000] if family == "ridge" else [7, 15]
    folds = []
    for cut in pd.date_range("2016-01-01", "2019-01-01", freq="YS"):
        train = data[data.mature_at < cut]
        valid = data[(data.decision_at.dt.year == cut.year) & (data.mature_at < "2020-01-01")]
        assert train.mature_at.max() < cut <= valid.decision_at.min()
        folds.append((train, valid))

    def loss(cols, parameter):
        errors = []
        for train, valid in folds:
            model = estimator(family, parameter).fit(train[cols], train.basis)
            pred = model.predict(valid[cols])
            if mode in ("spread", "cost_basis"):
                errors.append(np.where(pred > 0, valid.forward, valid.target))
            else:
                errors.append(np.abs(np.maximum(pred, -0.99) - valid.basis.to_numpy()))
        return np.concatenate(errors).mean()

    scores = {p: np.mean([loss(cols, p) for cols in features.values()]) for p in grid}
    return min(scores, key=scores.get), scores
