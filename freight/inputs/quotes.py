import numpy as np
import pandas as pd

from . import read

TARIFF = {
    "Twin Cities": 6.19,
    "Mid-Mississippi": 5.32,
    "Lower Illinois": 4.64,
    "St. Louis": 3.99,
    "Cincinnati": 4.69,
    "Lower Ohio": 4.04,
    "Cairo-Memphis": 3.14,
}


def quotes_and_spot(ohio_rate):
    tariff = {**TARIFF, "Lower Ohio": ohio_rate}
    spot = read("freight/spot")
    assert set(spot.location).issubset(tariff), "Unknown market must be reconciled explicitly."
    assert not spot.duplicated(["date", "location"]).any()
    spot["s"] = pd.to_numeric(spot.rate, errors="coerce") * spot.location.map(tariff) / 100
    spot["period"] = spot.date.dt.to_period("M")
    monthly = (
        spot.groupby(["period", "location"])
        .agg(target=("s", "mean"), n_spot=("s", "count"))
        .reset_index()
    )
    monthly = monthly[monthly.n_spot >= 2]
    quotes = spot[["date", "location", "s"]].copy()
    feature_price = []
    for label, ident in [("f1", "freight/near"), ("f3", "freight/deferred")]:
        d = read(ident)
        assert not d.duplicated(["date", "location"]).any()
        d["delivery_month"] = pd.to_numeric(d.rate_month, errors="raise").astype(int)
        assert d.delivery_month.between(1, 12).all()
        d[label] = pd.to_numeric(d.rate, errors="coerce") * d.location.map(tariff) / 100
        offset = (d.delivery_month - d.date.dt.month) % 12
        offset = offset.where(offset > 0, 12)
        d[label + "_period"] = pd.PeriodIndex(d.date, freq="M") + offset.to_numpy()
        quotes = quotes.merge(
            d[["date", "location", label, label + "_period"]],
            on=["date", "location"],
            how="left",
            validate="1:1",
        )
    quotes = quotes.sort_values(["location", "date"])
    quotes["log_spot"] = np.log(quotes.s)
    for lag in [1, 4, 13, 52]:
        col = "spot_change_" + str(lag)
        quotes[col] = quotes.groupby("location").log_spot.diff(lag)
        feature_price.append(col)
    for lag in [1, 4]:
        col = "spot_lag_" + str(lag)
        quotes[col] = quotes.groupby("location").s.shift(lag)
        feature_price.append(col)
    quotes["f1_spot"] = quotes.f1 / quotes.s - 1
    quotes["f3_spot"] = quotes.f3 / quotes.s - 1
    quotes["term_slope"] = quotes.f3 / quotes.f1 - 1
    quote_feats = ["log_spot", "f1_spot", "f3_spot", "term_slope"] + feature_price

    return quotes, monthly, quote_feats, spot
