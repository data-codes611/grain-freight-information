from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from freight import RESULTS

from .forecast import forecast
from .sample import EXTENDED, MARKETS, SENSITIVITY


def train():
    pairs = [(h, f) for h in (1, 3) for f in ("hgb", "ridge")]
    modes = [*MARKETS, "curve", "spread", "cost_basis", *EXTENDED]
    with ProcessPoolExecutor(max_workers=6) as pool:
        primary = list(pool.map(forecast, [("pooled", h, f, None) for h, f in pairs]))
        params = {key: frame.param.iat[0] for key, (frame, _) in zip(pairs, primary, strict=True)}
        jobs = [(m, h, f, None) for m in modes for h, f in pairs]
        jobs += [("fixed_spread", h, f, params[h, f]) for h, f in pairs]
        jobs += [(m, h, "hgb", params[h, "hgb"]) for m in SENSITIVITY for h in (1, 3)]
        runs = primary + list(pool.map(forecast, jobs))
    forecasts = pd.concat([d for d, _ in runs], ignore_index=True)
    scores = [s for _, trials in runs for s in trials]
    pd.DataFrame(
        scores, columns=["mode", "horizon", "family", "parameter", "validation_loss", "selected"]
    ).to_csv(RESULTS / "tuning.csv", index=False)
    forecasts.to_parquet(RESULTS / "forecasts.parquet", index=False)
    return forecasts
